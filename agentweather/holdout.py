"""Evaluate frozen model selections once on previously uninspected Jan-Jun 2026."""
import argparse
import calendar
import hashlib
import json
import platform
import importlib.metadata
from datetime import date

import joblib
import numpy as np
import pandas as pd

from scripts.collect_sample import collect, SOURCES, validate_hourly
from .common import ROOT, write_json, now_utc, artifact_path
from .data import load_history, features_for, horizon_targets, sequence_array, encoded_observations, seasonal_naive, decode, METRICS
from .models import ridge_predict, statistical_predict, lstm_predict
from .train import scores


def family_predictions_for(saved, frame, features, seq, positions):
    x, index = features.iloc[positions], frame.index[positions]
    family_predictions = {"seasonal_naive": seasonal_naive(frame, positions), "ridge": ridge_predict(saved["ridge"], x),
                          "sarimax": statistical_predict(saved["sarimax"], index, encoded_observations(frame).to_numpy()[positions]),
                          "lstm": lstm_predict(saved["lstm"], seq[positions])}
    if "rain_24h" in saved:
        family_predictions["ridge_rain_logistic"] = family_predictions["ridge"].copy()
        family_predictions["ridge_rain_logistic"][:, -1, -1] = saved["rain_24h"].predict_proba(x)[:, 1]
    if "rain_tree_24h" in saved:
        family_predictions["ridge_rain_trees"] = family_predictions["ridge"].copy()
        family_predictions["ridge_rain_trees"][:, -1, -1] = saved["rain_tree_24h"].predict(x)
    if "wind_flow_24h" in saved:
        from .wind import flow_features
        family_predictions["ridge_wind_flow"] = family_predictions["ridge"].copy()
        family_predictions["ridge_wind_flow"][:, -1, 6] = saved["wind_flow_24h"].predict(flow_features(features).iloc[positions])
    if "wind_trajectory" in saved:
        from .wind import flow_features
        family_predictions["ridge_wind_trajectory"] = family_predictions["ridge"].copy()
        family_predictions["ridge_wind_trajectory"][:, :, 6] = saved["wind_trajectory"].predict(flow_features(features).iloc[positions])
    if "rain_climate" in saved:
        from .rain_climate import climate_predictions, add_rain_climate
        climate = climate_predictions(saved["rain_climate"], index)
        for base in ("ridge", "lstm"):
            family_predictions[base + "_rain_climate"] = add_rain_climate(family_predictions[base], climate)
    if "rain_regime" in saved:
        family_predictions["rain_regime"] = family_predictions["ridge"].copy()
        family_predictions["rain_regime"][:, :, [2, 7]] = saved["rain_regime"].predict(x)
    if "hourly_boost" in saved:
        family_predictions["hourly_boost"] = saved["hourly_boost"].predict(x)
        from .hourly_boost import with_final_lead
        for metric in saved.get("final_lead_models", {}):
            family_predictions["boost_preserve_" + metric] = with_final_lead(family_predictions["hourly_boost"], x, metric, saved)
        if "wind_trajectory" in saved:
            from .wind import blend_bearings
            combined = family_predictions["hourly_boost"].copy()
            combined[:, :, 6] = blend_bearings(combined[:, :, 6], family_predictions["ridge_wind_trajectory"][:, :, 6])
            family_predictions["wind_vector_blend"] = combined
    return family_predictions


def freeze(reproduce=False):
    path = ROOT / "models/registry/current.json"
    if reproduce and (ROOT / "docs/final_holdout/registry.json").exists():
        path = ROOT / "docs/final_holdout/registry.json"
    registry = json.loads(path.read_text())
    paths = {selection["artifact"] for selection in registry["selections"].values()}
    return registry, {"registry_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "artifacts": {path: hashlib.sha256((artifact_path(path)/"models.joblib").read_bytes()).hexdigest() for path in paths},
                      "code": {name: hashlib.sha256((ROOT/"agentweather"/name).read_bytes()).hexdigest() for name in ("data.py", "models.py")}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    output = ROOT / "docs/final_holdout/report.json"
    registry, frozen = freeze(args.reproduce)
    first_evaluated_at = None
    if output.exists():
        previous = json.loads(output.read_text())
        first_evaluated_at = previous["evaluated_at"]
        previous_freeze = previous["frozen"]
        # The original report also fingerprinted forecast.py, which this evaluator
        # never imports. Ignore that unused loader file for exact weight/model replay.
        previous_freeze["code"].pop("forecast.py", None)
        if not args.reproduce or previous_freeze != frozen:
            raise ValueError("Holdout was already evaluated. Reproduction requires unchanged frozen artifacts/code and --reproduce; do not tune on this period")
    write_json(ROOT / "data/final_holdout/frozen_before_evaluation.json", {"frozen_at": now_utc(), **frozen})
    chunks, manifest = [], []
    for month in range(1, 7):
        start, end = date(2026, month, 1), date(2026, month, calendar.monthrange(2026, month)[1])
        frames = []
        for source in SOURCES:
            folder = ROOT / "data/final_holdout" / f"{start}_{end}" / source
            if args.download and not (folder / "response.json").exists():
                collect(source, start, end, ROOT / "data/final_holdout", verbose=False)
            payload = json.loads((folder/"response.json").read_text())
            hourly = validate_hourly(payload, SOURCES[source]["variables"], start, end)
            frames.append(pd.DataFrame({field: hourly[field] for field in SOURCES[source]["variables"]}, index=pd.to_datetime(hourly["time"], utc=True)))
            manifest.append({"source": source, "start": str(start), "end": str(end), "sha256": hashlib.sha256((folder/"response.json").read_bytes()).hexdigest(),
                             "provenance": json.loads((folder/"summary.json").read_text())})
        chunks.append(frames[0].join(frames[1]))
        print(f"Holdout source month {month}/6 validated", flush=True)
    history, _ = load_history()
    test = pd.concat(chunks)
    frame = pd.concat([history, test])
    if not np.isfinite(frame.to_numpy()).all() or frame.index.has_duplicates:
        raise ValueError("Holdout source is missing or duplicated; evaluate no scores")
    features, _ = features_for(frame)
    targets = horizon_targets(frame)
    seq = sequence_array(features)
    ready = (frame.index >= pd.Timestamp("2026-01-01", tz="UTC")) & np.isfinite(targets).all(axis=(1, 2))
    positions = np.flatnonzero(ready)
    actual = decode(targets[positions])
    # Frozen per-output selections may refer to different immutable experiments.
    selected = np.empty_like(actual)
    predictions, all_scores = {}, []
    for relative in frozen["artifacts"]:
        saved = joblib.load(artifact_path(relative)/"models.joblib")
        family_predictions = family_predictions_for(saved, frame, features, seq, positions)
        for metric, selection in registry["selections"].items():
            if selection["artifact"] == relative:
                col = METRICS.index(metric)
                selected[..., col] = family_predictions[selection["family"]][..., col]
                if "daily_repeat_weight" in selection:
                    weight = selection["daily_repeat_weight"]
                    until = selection.get("daily_repeat_until", 24)
                    selected[:, :until, col] = ((1 - weight) * selected[:, :until, col]
                                                + weight * family_predictions["seasonal_naive"][:, :until, col])
                for horizon in selection.get("daily_repeat_horizons", {}):
                    lead = int(horizon) - 1
                    selected[:, lead, col] = family_predictions["seasonal_naive"][:, lead, col]
                if selection.get("gfs_weight"):
                    from .vintage_wind import blend_wind, evaluation_reference
                    selected[..., col] = blend_wind(selected[..., col], evaluation_reference(frame.index[positions]), selection["gfs_weight"])
        for name, prediction in family_predictions.items():
            predictions[f"{relative}:{name}"] = prediction
    all_scores += scores(actual, selected, "frozen_selected")
    # Also compare the required daily seasonal naive baseline over the same hours.
    all_scores += scores(actual, seasonal_naive(frame, positions), "seasonal_naive")
    # Fixed before this holdout: reuse the original training-only event frequency.
    from scripts.prepare_forecasting import regression_scores
    original_baselines = json.loads((ROOT/"docs/forecasting/baseline_24h.json").read_text())
    probability = next(row["training_probability"] for row in original_baselines["scores"] if row["baseline"] == "training_rain_frequency")
    for horizon in range(24):
        y = actual[:, horizon, -1]
        p = np.full(len(y), probability)
        all_scores.append({"family": "training_rain_frequency", "horizon": horizon+1, "metric": "rain_probability",
                           **regression_scores(y, p), "brier": float(np.mean((y-p)**2))})
    report = {"evaluated_at": first_evaluated_at or now_utc(), "reproduced_at": now_utc() if first_evaluated_at else None,
              "frozen": frozen, "start": "2026-01-01", "end": "2026-06-30",
              "rain_training_frequency": probability,
              "versions": {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scikit-learn", "torch", "statsmodels")}},
              "examples": len(positions), "source_hours": len(test), "manifest": manifest, "scores": all_scores,
              "limitations": ["Retrospective modelled labels; issue-time publication latency not simulated", "Not independent Faisalabad station verification", "No tuning, refitting, model reselection, or promotion performed on holdout"]}
    write_json(output, report)
    pd.DataFrame(all_scores).to_csv(output.parent/"scores.csv", index=False)
    print(pd.DataFrame([row for row in all_scores if row["horizon"] == 24])[["family", "metric", "mae", "rmse", "r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
