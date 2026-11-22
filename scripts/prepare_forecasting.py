"""Build causal offline features, +24h labels, and a seasonal naive benchmark.

This is a retrospective experiment, not a simulation of ERA5 publication times.
Raw data is never imputed or overwritten. All output datasets stay local.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/faisalabad_2023_2025_unimputed.csv"
FIELDS = ["temperature_2m", "relative_humidity_2m", "precipitation",
          "wind_speed_10m", "wind_direction_10m", "us_aqi", "pm2_5", "pm10", "uv_index"]
SCALARS = [field for field in FIELDS if field != "wind_direction_10m"]
OUTPUTS = ["us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m",
           "uv_index", "wind_speed_10m", "wind_direction_10m", "rain_event"]
RAIN_THRESHOLD = 0.1  # Strictly greater than this hourly amount, in mm.
CALM_THRESHOLD = 0.5  # m/s; used only to mask direction evaluation.
HORIZON = 24
VALIDATION_START = pd.Timestamp("2025-01-01", tz="UTC")


def normalize(frame):
    """Validate a single city and regularize to UTC hours, leaving gaps as NaN."""
    frame = frame.copy(deep=True)
    if set(frame.columns) != {"city", "timestamp_utc", *FIELDS}:
        raise ValueError("Unexpected source schema")
    if frame.empty or frame["city"].isna().any() or set(frame["city"]) != {"Faisalabad"}:
        raise ValueError("Expected nonempty Faisalabad data")
    times = pd.to_datetime(frame.pop("timestamp_utc"), utc=True, errors="raise")
    if times.isna().any() or times.duplicated().any() or not times.is_monotonic_increasing:
        raise ValueError("Timestamps must be present, unique, and increasing")
    if not (times == times.dt.floor("h")).all():
        raise ValueError("Timestamps must be on exact hours")
    frame = frame.drop(columns="city")
    frame.index = pd.DatetimeIndex(times)
    for field in FIELDS:
        frame[field] = pd.to_numeric(frame[field], errors="raise").astype(float)
    if np.isinf(frame[FIELDS].to_numpy()).any():
        raise ValueError("Infinite values are invalid")
    bounds = {field: (0, None) for field in FIELDS if field != "temperature_2m"}
    bounds.update(relative_humidity_2m=(0, 100), wind_direction_10m=(0, 360))
    for field, (low, high) in bounds.items():
        if (frame[field] < low).any() or (high is not None and (frame[field] > high).any()):
            raise ValueError(f"Out-of-range source values: {field}")
    grid = pd.date_range(times.iloc[0], times.iloc[-1], freq="h", name="issue_time_utc")
    return frame.reindex(grid)


def make_features(observations):
    """Information through t only, assuming the t record is already available."""
    parts = {}
    local = observations.index.tz_convert("Asia/Karachi")
    target_local = (observations.index + pd.Timedelta(hours=HORIZON)).tz_convert("Asia/Karachi")
    for prefix, index in [("issue", local), ("target", target_local)]:
        parts[f"{prefix}_hour"] = index.hour
        parts[f"{prefix}_day_of_week"] = index.day_of_week
        parts[f"{prefix}_month"] = index.month
        for name, values, period in [("hour", index.hour, 24), ("month", index.month - 1, 12)]:
            parts[f"{prefix}_{name}_sin"] = np.sin(2 * np.pi * values / period)
            parts[f"{prefix}_{name}_cos"] = np.cos(2 * np.pi * values / period)
    circular = np.deg2rad(observations["wind_direction_10m"] % 360)
    channels = {field: observations[field] for field in SCALARS}
    channels["wind_direction_sin"] = np.sin(circular)
    channels["wind_direction_cos"] = np.cos(circular)
    for field, series in channels.items():
        parts[f"{field}_now"] = series
        for lag in (1, 24, 168):
            parts[f"{field}_lag_{lag}h"] = series.shift(lag)
        for window in (3, 24):
            parts[f"{field}_mean_{window}h"] = series.rolling(window, min_periods=window).mean()
        for lag in (1, 24):
            parts[f"{field}_change_{lag}h"] = series - series.shift(lag)
    # Flags are review aids, not reasons to replace or remove source extremes.
    parts["temperature_jump_review"] = observations["temperature_2m"].diff().abs().ge(6).astype(int)
    parts["calm_wind"] = observations["wind_speed_10m"].lt(CALM_THRESHOLD).astype(int)
    return pd.DataFrame(parts, index=observations.index)


def make_targets(observations):
    targets = observations[OUTPUTS[:-1]].shift(-HORIZON).copy()
    rain = targets["precipitation"]
    # Unknown future amounts must stay unknown, not become dry labels.
    targets["rain_event"] = rain.gt(RAIN_THRESHOLD).astype(float).where(rain.notna())
    targets["wind_direction_10m"] %= 360
    targets.columns = [f"target_{field}" for field in targets]
    return targets


def partition(features, targets, validation_start=VALIDATION_START):
    """Purge training labels reaching validation; reserve newest 24 hours."""
    if not features.index.equals(targets.index):
        raise ValueError("Feature and target timestamps differ")
    target_time = features.index + pd.Timedelta(hours=HORIZON)
    ready = features.notna().all(axis=1) & targets.notna().all(axis=1)
    newest = features.index > features.index[-1] - pd.Timedelta(hours=HORIZON)
    train = ready & ~newest & (target_time < validation_start)
    validation = ready & ~newest & (features.index >= validation_start)
    purged = ready & ~newest & (features.index < validation_start) & (target_time >= validation_start)
    return {"train": train, "validation": validation, "purged": purged,
            "forecast_only": newest, "feature_ready": features.notna().all(axis=1)}


def regression_scores(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    error = predicted - actual
    total = np.sum((actual - actual.mean()) ** 2)
    return {"n": len(actual), "mae": float(np.mean(np.abs(error))),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "r2": float(1 - np.sum(error ** 2) / total) if total else None}


def angular_errors(actual, predicted):
    return np.abs((np.asarray(predicted) - np.asarray(actual) + 180) % 360 - 180)


def evaluate_baselines(observations, targets, masks):
    """At t+24 the same-hour previous-day forecast is the observed value at t."""
    train, validation = masks["train"], masks["validation"]
    if not train.any() or not validation.any():
        raise ValueError("Both training and validation need eligible examples")
    rows = []
    for field in OUTPUTS:
        actual = targets.loc[validation, f"target_{field}"]
        predicted = (observations.loc[validation, "precipitation"] > RAIN_THRESHOLD).astype(float) if field == "rain_event" else observations.loc[validation, field]
        if field == "wind_direction_10m":
            predicted %= 360
        row = {"baseline": "daily_seasonal_naive", "output": field,
               **regression_scores(actual, predicted)}
        if field == "wind_direction_10m":
            # Ordinary degree scores are included for the brief, but wrap badly.
            eligible = (targets.loc[validation, "target_wind_speed_10m"] >= CALM_THRESHOLD) & (observations.loc[validation, "wind_speed_10m"] >= CALM_THRESHOLD)
            errors = angular_errors(actual[eligible], predicted[eligible])
            row.update(angular_n=int(eligible.sum()), angular_mae=float(errors.mean()) if len(errors) else None,
                       angular_rmse=float(np.sqrt(np.mean(errors ** 2))) if len(errors) else None)
        if field == "rain_event":
            row.update(probability_scores(actual, predicted))
        rows.append(row)
    # A second rain probability reference learns only training event frequency.
    probability = float(targets.loc[train, "target_rain_event"].mean())
    actual = targets.loc[validation, "target_rain_event"]
    prediction = np.full(len(actual), probability)
    rows.append({"baseline": "training_rain_frequency", "output": "rain_event",
                 "training_probability": probability, **regression_scores(actual, prediction),
                 **probability_scores(actual, prediction)})
    return rows


def probability_scores(actual, predicted):
    y, p = np.asarray(actual), np.asarray(predicted)
    wet = y == 1
    predicted_wet = p >= 0.5
    true_positive = int((wet & predicted_wet).sum())
    predicted_count = int(predicted_wet.sum())
    return {"brier_score": float(np.mean((p-y)**2)), "wet_hours": int(wet.sum()),
            "wet_precision_at_0_5": true_positive / predicted_count if predicted_count else None,
            "wet_recall_at_0_5": true_positive / int(wet.sum()) if wet.any() else None}


def save_examples(path, features, targets, mask):
    result = features.loc[mask].join(targets.loc[mask])
    result.insert(0, "target_time_utc", result.index + pd.Timedelta(hours=HORIZON))
    result.to_csv(path, index_label="issue_time_utc")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    args = parser.parse_args()
    fingerprint = hashlib.sha256(args.input.read_bytes()).hexdigest()
    audit = json.loads((ROOT / "docs/audit_2023_2025/summary.json").read_text())
    if fingerprint != audit["joined_dataset_sha256"]:
        raise ValueError("Input differs from the audited history; audit the source first")
    observations = normalize(pd.read_csv(args.input))
    features = make_features(observations)
    targets = make_targets(observations)
    masks = partition(features, targets)
    scores = evaluate_baselines(observations, targets, masks)
    out = ROOT / "data/forecasting"
    report = ROOT / "docs/forecasting"
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "forecast_only"):
        save_examples(out / f"{name}_24h.csv", features, targets, masks[name])
    summary = {"input_sha256": fingerprint, "horizon_hours": HORIZON,
               "rain_event_definition": "precipitation > 0.1 mm during target hourly interval",
               "rain_label_caveat": "Total precipitation is a proxy for rain; phase is not observed",
               "direction_calm_cutoff_m_s": CALM_THRESHOLD,
               "feature_count": len(features.columns), "feature_columns": list(features.columns),
               "source_rows": len(observations), "source_missing_values": int(observations.isna().sum().sum()),
               "feature_incomplete_rows": int((~masks["feature_ready"]).sum()),
               "split_counts": {key: int(masks[key].sum()) for key in ("train", "validation", "purged", "forecast_only")},
               "validation_start_utc": VALIDATION_START.isoformat(),
               "split_ranges": {}, "scores": scores,
               "limitations": ["Offline reanalysis benchmark assumes the issue-hour record is available; real publication latency is not simulated.",
                               "All 2023-2025 data was explored. Validation is development-only; no untouched test is claimed.",
                               "Only the +24h horizon is implemented. Next-24-hour forecasts remain pending."]}
    for name in ("train", "validation"):
        index = features.index[masks[name]]
        summary["split_ranges"][name] = {"first_issue": index[0].isoformat(), "last_issue": index[-1].isoformat(),
                                        "last_target": (index[-1] + pd.Timedelta(hours=HORIZON)).isoformat()}
    if hashlib.sha256(args.input.read_bytes()).hexdigest() != fingerprint:
        raise RuntimeError("Source file changed during preparation")
    (report / "baseline_24h.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame(scores).to_csv(report / "baseline_24h.csv", index=False)
    (report / "feature_schema.json").write_text(json.dumps({"features": list(features.columns), "targets": list(targets.columns)}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: summary[key] for key in ("source_rows", "feature_count", "feature_incomplete_rows", "split_counts")}, indent=2))


if __name__ == "__main__":
    main()
