"""Evaluate the saved rain and direction challengers on later archived hours."""
import argparse
from datetime import date
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from agentweather.common import ROOT, artifact_path, write_json
from agentweather.data import features_for, METRICS
from agentweather.ingest import align_payload
from agentweather.models import ridge_predict
from scripts.collect_sample import collect, SOURCES, validate_hourly


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    model_path = ROOT / "models/challengers_24h/trees.joblib"
    frozen = hashlib.sha256(model_path.read_bytes()).hexdigest()
    challengers = joblib.load(model_path)
    start, end = date(2026, 6, 23), date(2026, 11, 30)
    storage = ROOT / "data/challenger_check"
    frames, source_hashes = [], {}
    for name, config in SOURCES.items():
        path = storage/f"{start}_{end}"/name/"response.json"
        if args.download and not path.exists():
            collect(name, start, end, storage)
        payload = json.loads(path.read_bytes())
        validate_hourly(payload, config["variables"], start, end)
        frames.append(align_payload(payload, config["variables"]))
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    frame = frames[0].join(frames[1])
    features, _ = features_for(frame)
    future = frame.shift(-24)
    valid = (frame.index >= pd.Timestamp("2026-07-01", tz="UTC")) & features.notna().all(axis=1) & future.notna().all(axis=1)
    x = features.loc[valid, challengers["feature_columns"]]
    actual = future.loc[valid]
    registry = json.loads((ROOT/"docs/final_holdout/registry.json").read_text())
    def load(metric):
        return joblib.load(artifact_path(registry["selections"][metric]["artifact"])/"models.joblib")
    wind = ridge_predict(load("wind_direction_10m")["ridge"], x)[:, -1, METRICS.index("wind_direction_10m")]
    prob = load("rain_probability")["rain_24h"].predict_proba(x)[:, 1]
    xy = challengers["wind"].predict(x)
    windy = actual.wind_speed_10m >= .5
    wet = (actual.precipitation > .1).astype(float)
    frequency = json.loads((ROOT/"docs/final_holdout/report.json").read_text())["rain_training_frequency"]
    def brier(p):
        return float(np.mean((wet-p)**2))
    def angular(d):
        error = (actual.wind_direction_10m - d + 180) % 360 - 180
        return float(np.sqrt(np.mean(error[windy]**2)))
    result = {"challenger_sha256": frozen, "source_sha256": source_hashes, "first_issue": x.index[0].isoformat(),
              "last_issue": x.index[-1].isoformat(), "issue_hours": len(x), "wet_target_hours": int(wet.sum()),
              "wind_direction_scored_hours": int(windy.sum()), "rain_brier": {"incumbent": brier(prob),
              "training_frequency": brier(frequency), "extra_trees": brier(challengers["rain"].predict(x))},
              "direction_angular_rmse_degrees": {"incumbent": angular(wind),
              "extra_trees": angular(np.rad2deg(np.arctan2(xy[:, 0], xy[:, 1]))) }}
    write_json(ROOT/"docs/model_comparison/challenger_later_period.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
