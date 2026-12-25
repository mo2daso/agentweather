"""Score issue-time external wind forecasts and the served model on later archive hours."""
import json

import numpy as np
import pandas as pd

from .cloud import project
from .common import ROOT, write_json


def summarize(states, archive):
    seen = set()
    pairs = []
    for state in sorted(states, key=lambda item: item["created_at"]):
        if state.get("mode") != "experimental_live_model_estimates":
            continue
        weather = next((s for s in state.get("source_manifest", []) if isinstance(s, dict) and s.get("source") == "weather"), {})
        reference = weather.get("wind_reference", {})
        for row in state["forecasts"]:
            hour = pd.Timestamp(row["target_time"])
            key = (row["issue_time"], hour)
            if key in seen or row["target_time"] not in reference or hour not in archive.index:
                continue
            if pd.Timestamp(weather["retrieved_at"]) >= hour or pd.Timestamp(state["created_at"]) >= hour:
                continue
            obs = archive.loc[hour]
            if not np.isfinite(obs["wind_speed_10m"]) or obs["wind_speed_10m"] < .5 or not np.isfinite(obs["wind_direction_10m"]):
                continue
            seen.add(key)
            errors = [abs((pred - obs["wind_direction_10m"] + 180) % 360 - 180)
                      for pred in (row["wind_direction_10m"], reference[row["target_time"]])]
            pairs.append({"horizon": row["horizon"], "hour": hour, "model": errors[0], "provider": errors[1]})
    report = {"reference": "later ERA5 archive, target wind speed >= 0.5 m/s", "matched_pairs": len(pairs), "by_horizon": []}
    if pairs:
        table = pd.DataFrame(pairs)
        for horizon, group in table.groupby("horizon"):
            report["by_horizon"].append({"horizon": int(horizon), "distinct_hours": int(group.hour.nunique()),
                                         "model_angular_mae": float(group.model.mean()),
                                         "provider_angular_mae": float(group.provider.mean())})
    return report


def main():
    fs = project().get_feature_store()
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=90)).value // 1_000_000
    table = fs.get_feature_group("agentweather_states", version=1).read(start_time=start)
    raw = fs.get_feature_group("agentweather_raw", version=1).read(start_time=start)
    archive = raw.loc[raw.source_kind == "ERA5_and_CAMS_archive"].copy()
    archive.index = pd.to_datetime(archive.event_time, unit="ms", utc=True)
    from .operational_quality import matched_performance
    states = [json.loads(value) for value in table.payload]
    result = summarize(states, archive)
    quality = matched_performance(states, raw, pd.Timestamp.now(tz="UTC"))
    write_json(ROOT / "logs/issued-forecast-scores.json", quality)
    write_json(ROOT / "logs/wind-reference.json", result)
    print(f"Matched {result['matched_pairs']} pairs against the later archive")


if __name__ == "__main__":
    main()
