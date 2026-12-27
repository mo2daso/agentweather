"""Train and compare all families on all 24 horizons; save experimental registry."""
import argparse
import hashlib
import json
import platform
import importlib.metadata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .common import ROOT, now_utc, write_json
from .data import (METRICS, load_history, features_for, encoded_observations,
                   horizon_targets, sequence_array, seasonal_naive, decode)
from .models import fit_ridge, ridge_predict, fit_statistical, statistical_predict, fit_lstm, lstm_predict
from scripts.prepare_forecasting import regression_scores, angular_errors


def scores(actual, predicted, family):
    if actual.shape != predicted.shape or not np.isfinite(predicted).all():
        raise ValueError("Prediction shape/values invalid")
    rows = []
    for horizon in range(24):
        for col, metric in enumerate(METRICS):
            row = {"family": family, "horizon": horizon+1, "metric": metric,
                   **regression_scores(actual[:, horizon, col], predicted[:, horizon, col])}
            if metric == "rain_probability":
                row["brier"] = float(np.mean((actual[:, horizon, col]-predicted[:, horizon, col])**2))
            if metric == "wind_direction_10m":
                mask = actual[:, horizon, 5] >= .5
                error = angular_errors(actual[mask, horizon, col], predicted[mask, horizon, col])
                row["angular_n"] = int(mask.sum())
                row["angular_rmse"] = float(np.sqrt(np.mean(error**2))) if len(error) else None
            rows.append(row)
    return rows


def selection_loss(row):
    return row.get("brier", row.get("angular_rmse", row["rmse"]))


def with_uv_fallback(selection, report):
    """Keep the lower 2025 validation RMSE at each lead of this fitted UV model."""
    scores_by_family = {(row["family"], row["horizon"]): row["rmse"]
                        for row in report["scores"] if row["metric"] == "uv_index"}
    fallback = {}
    for h in range(1, 24):
        baseline = scores_by_family.get(("seasonal_naive", h))
        fitted = scores_by_family.get((selection["family"], h))
        if baseline is not None and fitted is not None and baseline < fitted:
            fallback[str(h)] = baseline
    return {**selection, "daily_repeat_horizons": fallback}


def register(report, directory):
    path = ROOT / "models/registry/current.json"
    previous = json.loads(path.read_text()) if path.exists() else {"selections": {}}
    if previous.get("input_sha256", report["input_sha256"]) != report["input_sha256"]:
        raise ValueError("Registry comparisons require identical source data and validation protocol")
    selected, decisions = {}, []
    for metric in METRICS:
        candidates = [row for row in report["scores"] if row["horizon"] == 24 and row["metric"] == metric]
        candidate = min(candidates, key=selection_loss)
        old = previous["selections"].get(metric)
        improved = old is None or selection_loss(candidate) < old["loss"]
        selected[metric] = {"family": candidate["family"], "loss": selection_loss(candidate),
                            "artifact": directory.relative_to(ROOT).as_posix(), "validation_rmse": candidate.get("angular_rmse", candidate["rmse"])} if improved else old
        if metric == "uv_index" and improved:
            selected[metric] = with_uv_fallback(selected[metric], report)
        decisions.append({"metric": metric, "action": "accept" if improved else "retain_incumbent", "candidate": candidate["family"]})
    current = {"updated_at": now_utc(), "status": "offline_experiment_not_live_validated",
               "input_sha256": report["input_sha256"], "validation": "2025 development, all horizons 1-24; choose on +24h",
               "selections": selected, "decisions": decisions}
    write_json(path, current)
    return current


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--resume-artifact", type=Path, help="Resume evaluation after interrupted reporting; source/schema must match")
    parser.add_argument("--feature-store", action="store_true", help="Train using verified Hopsworks raw and feature tables")
    parser.add_argument("--operational", action="store_true", help="Train from the growing archive and compare directly with deployed weights")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epoch count must be positive")
    if args.operational:
        from .common import load_environment
        from .cloud import read_training_tables
        load_environment()
        import os
        if os.getenv("CONTINUITY_DIR"):
            from .continuity import training_tables
            frame, features, labels = training_tables()
        else:
            frame, features, labels = read_training_tables()
        expected_index = pd.date_range(frame.index[0], frame.index[-1], freq="h")
        if not frame.index.as_unit("ns").equals(expected_index.as_unit("ns")):
            raise ValueError("Training requires consecutive archive timestamps")
        expected_features, _ = features_for(frame)
        features = features[list(expected_features.columns)]
        pd.testing.assert_frame_equal(features, expected_features, check_dtype=False, check_names=False, check_freq=False)
        expected = encoded_observations(frame)
        labels = labels[list(expected.columns)]
        pd.testing.assert_frame_equal(labels, expected, check_dtype=False, check_names=False, check_freq=False)
        fingerprint = hashlib.sha256(pd.util.hash_pandas_object(frame, index=True).values.tobytes()).hexdigest()
        targets = np.stack([labels.shift(-h).to_numpy() for h in range(1, 25)], axis=1)
    else:
        frame, fingerprint = load_history()
        features, _ = features_for(frame)
        targets = horizon_targets(frame)
        if args.feature_store:
            from .common import load_environment
            from .cloud import read_training_tables
            load_environment()
            stored_raw, stored_features, stored_labels = read_training_tables()
            stored_raw = stored_raw.reindex(frame.index)
            pd.testing.assert_frame_equal(stored_raw, frame, check_dtype=False, check_names=False, check_freq=False)
            stored_features = stored_features.reindex(frame.index)[list(features.columns)]
            pd.testing.assert_frame_equal(stored_features, features, check_dtype=False, check_names=False, check_freq=False)
            frame, features = stored_raw, stored_features
            expected = encoded_observations(frame)
            labels = stored_labels.reindex(index=expected.index, columns=expected.columns)
            pd.testing.assert_frame_equal(labels, expected, check_dtype=False, check_names=False, check_freq=False)
            targets = np.stack([labels.shift(-h).to_numpy() for h in range(1, 25)], axis=1)
    sequences = sequence_array(features)
    ready = np.isfinite(sequences).all(axis=(1, 2)) & np.isfinite(targets).all(axis=(1, 2)) & features.notna().all(axis=1).to_numpy()
    boundary = pd.Timestamp("2025-01-01", tz="UTC")
    if args.operational:
        boundary = frame.index[-1].normalize() - pd.Timedelta(days=180)
    train = np.flatnonzero(ready & ((frame.index+pd.Timedelta(hours=24)) < boundary))
    validation = np.flatnonzero(ready & (frame.index >= boundary))
    if not len(train) or not len(validation):
        raise ValueError("Empty chronological split")
    print(f"Training {len(train)} examples; validation {len(validation)}; horizon-boundary purge enforced", flush=True)
    directory = ROOT / "models/experiments" / pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
    directory.mkdir(parents=True, exist_ok=False)
    x_train, x_validation = features.iloc[train], features.iloc[validation]
    if args.resume_artifact:
        previous = joblib.load(args.resume_artifact)
        if previous["input_sha256"] != fingerprint or previous["feature_columns"] != list(features.columns) or previous["lstm"]["epochs"] != args.epochs:
            raise ValueError("Resume artifact does not match this experiment")
        ridge, statistical, lstm = previous["ridge"], previous["sarimax"], previous["lstm"]
    else:
        ridge = fit_ridge(x_train, targets[train])
        print("Ridge fit complete", flush=True)
        statistical = fit_statistical(frame.index[train], encoded_observations(frame).to_numpy()[train])
        print("SARIMAX fits complete", flush=True)
        lstm = fit_lstm(sequences[train], targets[train], epochs=args.epochs)
    artifact = {"ridge": ridge, "sarimax": statistical, "lstm": lstm, "feature_columns": list(features.columns),
                "reference_features": features.iloc[train].iloc[::max(1, len(train)//500)].to_numpy(dtype=float),
                "reference_feature_columns": list(features.columns),
                "reference_targets": decode(targets[train]), "input_sha256": fingerprint}
    predictions = {"seasonal_naive": seasonal_naive(frame, validation), "ridge": ridge_predict(ridge, x_validation),
                   "sarimax": statistical_predict(statistical, frame.index[validation], encoded_observations(frame).to_numpy()[validation]),
                   "lstm": lstm_predict(lstm, sequences[validation])}
    actual = decode(targets[validation])
    rows = [row for family, prediction in predictions.items() for row in scores(actual, prediction, family)]
    # Preserve the earlier rain improvement at +24h rather than silently replacing it.
    from scripts.rain_probability import CONFIGS, RainProbabilityModel, chronological_blocks
    rain_labels = pd.Series(targets[:, -1, 8], index=frame.index)
    rain_blocks = chronological_blocks(frame.index, rain_labels, str((boundary - pd.DateOffset(months=6)).date()),
                                      str(boundary.date()), str((frame.index[-1] + pd.Timedelta(days=1)).date()))
    feature_ready = features.notna().all(axis=1).to_numpy()
    rain_fit, rain_calibration = rain_blocks["fit"] & feature_ready, rain_blocks["calibration"] & feature_ready
    rain = RainProbabilityModel(CONFIGS["weather_logistic"]).fit(features.loc[rain_fit], rain_labels.loc[rain_fit],
                                                              features.loc[rain_calibration], rain_labels.loc[rain_calibration])
    artifact["rain_24h"] = rain
    blended = predictions["ridge"].copy()
    blended[:, -1, -1] = rain.predict_proba(x_validation)[:, 1]
    rows += [row for row in scores(actual, blended, "ridge_rain_logistic") if row["metric"] == "rain_probability" and row["horizon"] == 24]
    from sklearn.ensemble import ExtraTreesRegressor
    tree = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=40, max_features=.6, random_state=17, n_jobs=2)
    artifact["rain_tree_24h"] = tree.fit(x_train, rain_labels.iloc[train])
    blended[:, -1, -1] = tree.predict(x_validation)
    rows += [row for row in scores(actual, blended, "ridge_rain_trees") if row["metric"] == "rain_probability" and row["horizon"] == 24]
    from .wind import FlowRidge, flow_features
    wind_features = flow_features(features)
    wind_positions = train[targets[train, -1, 5] >= .5]
    target_direction = frame["wind_direction_10m"].shift(-24)
    flow = FlowRidge().fit(wind_features.iloc[wind_positions], target_direction.iloc[wind_positions])
    artifact["wind_flow_24h"] = flow
    wind_predictions = predictions["ridge"].copy()
    wind_predictions[:, -1, 6] = flow.predict(wind_features.iloc[validation])
    rows += [row for row in scores(actual, wind_predictions, "ridge_wind_flow") if row["metric"] == "wind_direction_10m" and row["horizon"] == 24]
    if args.operational:
        from .hourly_boost import HourlyBoost, final_lead_models
        artifact["final_lead_models"] = final_lead_models(json.loads((ROOT / "models/registry/current.json").read_text()))
        artifact["hourly_boost"] = HourlyBoost().fit(x_train, targets[train])
        from .rain_climate import fit_rain_climate, RainRegime
        artifact["rain_climate"] = fit_rain_climate(frame.loc[frame.index < boundary])
        artifact["rain_regime"] = RainRegime().fit(x_train, targets[train], artifact["rain_climate"])
        from .drift import calibrate_thresholds
        from .serialization import reference_frame
        artifact["drift_thresholds"] = calibrate_thresholds(reference_frame(artifact), features.iloc[train])
        from .wind import WindTrajectory
        wind_actual = decode(targets[train])
        artifact["wind_trajectory"] = WindTrajectory().fit(wind_features.iloc[train], wind_actual[:, :, 6], wind_actual[:, :, 5])
    artifact_path = directory / "models.joblib"
    joblib.dump(artifact, artifact_path)
    restored = joblib.load(artifact_path)
    np.testing.assert_allclose(ridge_predict(restored["ridge"], x_validation.iloc[:3]), predictions["ridge"][:3], atol=1e-10)
    # Compare identical batch shapes: float32 kernels can vary slightly with batch size.
    np.testing.assert_allclose(lstm_predict(restored["lstm"], sequences[validation[:3]]), lstm_predict(lstm, sequences[validation[:3]]), atol=1e-6)
    report = {"created_at": now_utc(), "input_sha256": fingerprint, "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
              "train_rows": len(train), "validation_rows": len(validation), "train_last_target": (frame.index[train[-1]]+pd.Timedelta(hours=24)).isoformat(),
              "validation_first_issue": frame.index[validation[0]].isoformat(), "validation_last_target": (frame.index[validation[-1]]+pd.Timedelta(hours=24)).isoformat(),
              "epochs": args.epochs, "lstm_training_losses": lstm["losses"], "sarimax": statistical["diagnostics"], "scores": rows,
              "versions": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "torch", "statsmodels")}},
              "settings": {"ridge_alpha": 10, "sarimax_order": [1, 0, 0], "sarimax_seasonality": "daily and yearly Fourier regressors", "sarimax_maxiter": 100,
                           "lstm_hidden": 32, "lstm_sequence_hours": 24, "lstm_outputs": [24, 9], "lstm_batch": 256, "lstm_lr": .003,
                           "lstm_seed": 42, "lstm_epochs": args.epochs, "lstm_loss": "standardized MSE plus unweighted binary cross entropy", "gradient_clip": 1},
              "limitations": ["2025 was explored; no independent final-test claim", "Archive availability assumed at issue time", "Rain probability from Gaussian SARIMAX and bounded Ridge is not calibrated", "No live deployment promotion"]}
    if args.operational:
        from .promotion import select_live
        registry = select_live(report, directory, frame, features, sequences, validation, actual, restored)
    else:
        registry = register(report, directory)
    report["registry"] = registry
    write_json(directory / "metadata.json", report)
    write_json(ROOT / "docs/model_comparison/report.json", report)
    pd.DataFrame(rows).to_csv(ROOT / "docs/model_comparison/scores.csv", index=False)
    print(pd.DataFrame([r for r in rows if r["horizon"] == 24])[["family", "metric", "rmse", "mae", "r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
