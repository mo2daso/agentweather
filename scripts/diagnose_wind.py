"""Paired speed and season diagnostics; all group labels refer to the target hour."""
import json

import joblib
import numpy as np
import pandas as pd

from agentweather.common import ROOT, artifact_path, write_json
from agentweather.data import METRICS, features_for, load_history
from agentweather.ingest import align_payload
from agentweather.models import ridge_predict
from agentweather.wind import AngularRidge, FlowRidge, flow_features
from scripts.collect_sample import SOURCES


def read_pair(folder):
    frames = []
    for name, config in SOURCES.items():
        payload = json.loads((folder/name/"response.json").read_bytes())
        frames.append(align_payload(payload, config["variables"]))
    return frames[0].join(frames[1])


def compare(frame, start, end, ridge, challenger, flow):
    features, _ = features_for(frame)
    future = frame.shift(-24)
    valid = (frame.index >= pd.Timestamp(start, tz="UTC")) & (frame.index < pd.Timestamp(end, tz="UTC"))
    valid &= features.notna().all(axis=1) & future.notna().all(axis=1)
    x, actual = features.loc[valid], future.loc[valid]
    flow_prediction = flow.predict(flow_features(features).loc[valid])
    speed = actual.wind_speed_10m
    direction = actual.wind_direction_10m
    current = ridge_predict(ridge, x)[:, -1, METRICS.index("wind_direction_10m")]
    new = challenger.predict(x)
    months = (x.index + pd.Timedelta(hours=24)).tz_convert("Asia/Karachi").month
    season = pd.Series(np.array(["DJF","MAM","JJA","SON"])[(months % 12)//3], index=x.index)
    bands = pd.cut(speed, [0,.5,2,4,np.inf], right=False, labels=["calm (<0.5)", "0.5 to <2", "2 to <4", "4 or more"])
    errors = pd.DataFrame({"current": (current-direction+180)%360-180, "angular": (new-direction+180)%360-180, "flow": (flow_prediction-direction+180)%360-180})
    rows = []
    def record(kind, label, mask):
        sample = errors.loc[mask]
        if sample.empty:
            return
        row = {"group": kind, "label": label, "hours": len(sample)}
        for model in sample:
            row[model+"_rmse_deg"] = float(np.sqrt((sample[model]**2).mean()))
            row[model+"_mae_deg"] = float(sample[model].abs().mean())
            row[model+"_over_90_pct"] = float(100*(sample[model].abs()>90).mean())
        rows.append(row)
    record("overall", "noncalm", speed>=.5)
    for band in bands.cat.categories:
        record("speed_m_s", band, bands==band)
    for label in ("DJF","MAM","JJA","SON"):
        record("season_noncalm", label, (season==label)&(speed>=.5))
        for band in bands.cat.categories[1:]:
            record("season_and_speed", label+" | "+band, (season==label)&(bands==band))
    return rows


def main():
    history, digest = load_history()
    x, _ = features_for(history)
    target = history.shift(-24)
    train = (x.index+pd.Timedelta(hours=24)<pd.Timestamp("2025-01-01",tz="UTC")) & x.notna().all(axis=1) & (target.wind_speed_10m>=.5)
    model = AngularRidge().fit(x.loc[train], target.wind_direction_10m.loc[train])
    flow = FlowRidge().fit(flow_features(x).loc[train], target.wind_direction_10m.loc[train])
    registry = json.loads((ROOT/"docs/final_holdout/registry.json").read_text())
    ridge = joblib.load(artifact_path(registry["selections"]["wind_direction_10m"]["artifact"])/"models.joblib")["ridge"]
    folders = sorted((ROOT/"data/final_holdout").glob("2026-*_*"))
    assert len(folders)==6
    early = pd.concat([history.tail(192), *[read_pair(f) for f in folders]])
    late = read_pair(ROOT/"data/challenger_check/2026-06-23_2026-11-30")
    result = {}
    for label, frame, start, end in [("development", history,"2025-01-01","2026-01-01"),
            ("jan_jun",early,"2026-01-01","2026-07-01"), ("jul_nov",late,"2026-07-01","2026-12-01")]:
        assert frame.index.equals(pd.date_range(frame.index[0], periods=len(frame), freq="h", tz="UTC").as_unit(frame.index.unit))
        result[label] = compare(frame,start,end,ridge,model,flow)
        print(label, result[label][0], flush=True)
    write_json(ROOT/"docs/model_comparison/wind_diagnostics.json", {"source_sha256":digest,"training_hours":int(train.sum()),"periods":result})


if __name__=="__main__":
    main()
