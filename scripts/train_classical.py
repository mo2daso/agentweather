"""Fit the first offline +24h Ridge and rain probability models.

No model is promoted or deployed. Validation remains development-only.
"""

import hashlib
import json
from pathlib import Path
import platform
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import prepare_forecasting as prep

REGRESSION_OUTPUTS = prep.OUTPUTS[:6]


def fit_models(features, targets):
    if not features.index.equals(targets.index):
        raise ValueError("Training inputs and targets must align")
    if not np.isfinite(features.to_numpy()).all() or not np.isfinite(targets.to_numpy()).all():
        raise ValueError("Training requires complete finite inputs and labels")
    if targets["target_rain_event"].nunique() != 2:
        raise ValueError("Rain training needs both wet and dry examples")
    direction = np.deg2rad(targets["target_wind_direction_10m"])
    regression_targets = targets[[f"target_{field}" for field in REGRESSION_OUTPUTS]].copy()
    regression_targets["direction_sin"] = np.sin(direction)
    regression_targets["direction_cos"] = np.cos(direction)
    # Fixed first-run settings; these were not chosen by searching validation.
    regression = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    rain = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs"))
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        regression.fit(features, regression_targets)
        rain.fit(features, targets["target_rain_event"].astype(int))
    return {"regression": regression, "rain": rain, "feature_columns": list(features.columns),
            "horizon_hours": prep.HORIZON, "rain_threshold_mm": prep.RAIN_THRESHOLD}


def predict(models, features, observations):
    if list(features.columns) != models["feature_columns"]:
        raise ValueError("Prediction feature schema/order differs from training")
    if not features.index.equals(observations.index):
        raise ValueError("Prediction observations must align with features")
    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Incomplete features: skip and log instead of inventing predictions")
    with threadpool_limits(limits=1):
        raw = models["regression"].predict(features)
        probability = models["rain"].predict_proba(features)
    result = pd.DataFrame(raw[:, :6], columns=REGRESSION_OUTPUTS, index=features.index)
    # Bounds apply to predictions only. Training labels and raw source stay intact.
    for field in ("us_aqi", "precipitation", "uv_index", "wind_speed_10m"):
        result[field] = result[field].clip(lower=0)
    result["relative_humidity_2m"] = result["relative_humidity_2m"].clip(0, 100)
    direction = np.degrees(np.arctan2(raw[:, 6], raw[:, 7])) % 360
    length = np.hypot(raw[:, 6], raw[:, 7])
    result["wind_direction_10m"] = np.where(length < 1e-8, observations["wind_direction_10m"] % 360, direction)
    wet_column = list(models["rain"].classes_).index(1)
    result["rain_event"] = probability[:, wet_column]
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Model produced non-finite predictions")
    return result[prep.OUTPUTS]


def score_predictions(targets, predictions, observations):
    rows = []
    for field in prep.OUTPUTS:
        actual = targets[f"target_{field}"]
        predicted = predictions[field]
        row = {"model": "ridge_and_logistic", "output": field,
               **prep.regression_scores(actual, predicted)}
        if field == "rain_event":
            row.update(prep.probability_scores(actual, predicted))
        if field == "wind_direction_10m":
            # Same subset as the seasonal baseline for an apples-to-apples score.
            eligible = (targets["target_wind_speed_10m"] >= prep.CALM_THRESHOLD) & (observations["wind_speed_10m"] >= prep.CALM_THRESHOLD)
            error = prep.angular_errors(actual[eligible], predicted[eligible])
            row.update(angular_n=int(eligible.sum()), angular_mae=float(error.mean()) if len(error) else None,
                       angular_rmse=float(np.sqrt(np.mean(error ** 2))) if len(error) else None)
        rows.append(row)
    return rows


def save_predictions(path, predictions):
    predictions = predictions.copy()
    predictions.insert(0, "target_time_utc", predictions.index + pd.Timedelta(hours=prep.HORIZON))
    predictions.rename(columns={"rain_event": "rain_probability"}).to_csv(path, index_label="issue_time_utc")


def main():
    fingerprint = hashlib.sha256(prep.DATA.read_bytes()).hexdigest()
    audit = json.loads((prep.ROOT / "docs/audit_2023_2025/summary.json").read_text())
    if fingerprint != audit["joined_dataset_sha256"]:
        raise ValueError("Source fingerprint differs from the historical audit")
    observations = prep.normalize(pd.read_csv(prep.DATA))
    features, targets = prep.make_features(observations), prep.make_targets(observations)
    masks = prep.partition(features, targets)
    train, validation = masks["train"], masks["validation"]
    models = fit_models(features.loc[train], targets.loc[train])
    prediction = predict(models, features.loc[validation], observations.loc[validation])
    scores = score_predictions(targets.loc[validation], prediction, observations.loc[validation])
    baselines = prep.evaluate_baselines(observations, targets, masks)
    report = prep.ROOT / "docs/forecasting"
    artifacts = prep.ROOT / "models/classical_24h"
    local = prep.ROOT / "data/forecasting"
    for folder in (report, artifacts, local):
        folder.mkdir(parents=True, exist_ok=True)
    artifact = artifacts / "model.joblib"
    joblib.dump(models, artifact)
    restored = predict(joblib.load(artifact), features.loc[validation], observations.loc[validation])
    np.testing.assert_allclose(restored, prediction, atol=1e-12, rtol=1e-12)
    save_predictions(local / "classical_validation_predictions.csv", prediction)
    forecast_ready = masks["forecast_only"] & masks["feature_ready"]
    forecast = predict(models, features.loc[forecast_ready], observations.loc[forecast_ready])
    save_predictions(local / "classical_retrospective_forecasts.csv", forecast)
    comparisons = []
    for row in scores:
        baseline = next(b for b in baselines if b["output"] == row["output"])
        comparisons.append({"output": row["output"], "baseline_mae": baseline["mae"], "model_mae": row["mae"],
                            "baseline_rmse": baseline["rmse"], "model_rmse": row["rmse"],
                            "model_r2": row["r2"], "rmse_improvement_percent": 100 * (baseline["rmse"] - row["rmse"]) / baseline["rmse"]})
    metadata = {"model_name": "ridge_and_logistic", "horizon_hours": prep.HORIZON,
                "input_sha256": fingerprint, "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
                "settings": {"ridge_alpha": 10.0, "logistic_C": 1.0, "logistic_max_iter": 2000,
                             "rain_threshold_mm_strictly_greater_than": prep.RAIN_THRESHOLD,
                             "feature_scaling": "StandardScaler fitted on training only", "hyperparameter_search": False,
                             "direction": "Ridge sine/cosine targets, atan2 decode; issue direction fallback if vector length < 1e-8",
                             "prediction_bounds": "Nonnegative AQI/precipitation/UV/wind speed; humidity 0-100"},
                "train_rows": int(train.sum()), "validation_rows": int(validation.sum()),
                "first_train_issue": features.index[train][0].isoformat(), "last_train_target": (features.index[train][-1] + pd.Timedelta(hours=24)).isoformat(),
                "first_validation_issue": features.index[validation][0].isoformat(), "last_validation_target": (features.index[validation][-1] + pd.Timedelta(hours=24)).isoformat(),
                "retrospective_forecast_rows": len(forecast), "feature_columns": models["feature_columns"],
                "scores": scores, "comparisons": comparisons,
                "promotion_status": "Experiment only; no registry or promotion implemented",
                "limitations": ["2025 is explored development validation, not an untouched test.",
                                "Offline reanalysis assumes issue-hour availability; publication latency and live source shift are not simulated.",
                                "One +24h horizon only; no next-24-hour forecast trajectory.",
                                "Probability calibration, alert thresholds, and rolling-origin robustness are not established."]}
    if hashlib.sha256(prep.DATA.read_bytes()).hexdigest() != fingerprint:
        raise RuntimeError("Input changed during training")
    content = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    (report / "classical_24h.json").write_text(content, encoding="utf-8")
    (artifacts / "metadata.json").write_text(content, encoding="utf-8")
    pd.DataFrame(comparisons).to_csv(report / "classical_comparison.csv", index=False)
    print(pd.DataFrame(comparisons).to_string(index=False))
    print(f"Saved local model; verified reload predictions. Retrospective forecast rows: {len(forecast)}")


if __name__ == "__main__":
    main()
