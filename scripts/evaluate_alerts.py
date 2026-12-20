"""Replay the actual forecasting and alert pipeline on weekly 24-hour windows."""
import hashlib
import json
from collections import Counter

import pandas as pd

from agentweather.alerts import RULES, detect
from agentweather.common import ROOT, write_json
from agentweather.forecast import forecast
from scripts.diagnose_wind import read_pair


def main():
    folder = ROOT / "data/challenger_check/2026-06-23_2026-11-30"
    frame = read_pair(folder)
    cutoffs = pd.date_range("2026-07-01", "2026-11-29", freq="7D", tz="UTC")
    counts = {f"{metric}:{op}:{threshold}": Counter() for metric, op, threshold, *_ in RULES}
    for cutoff in cutoffs:
        inputs = frame.loc[:cutoff].tail(192)
        forecasts, _, _, _ = forecast(inputs)
        future = frame.loc[pd.to_datetime([row["target_time"] for row in forecasts], utc=True)].copy()
        if future.isna().any(axis=None) or len(future) != 24:
            raise ValueError(f"Incomplete reference window for {cutoff}")
        future["target_time"] = future.index.astype(str)
        predicted = {a["id"] for a in detect(forecasts)}
        observed = {a["id"] for a in detect(future.to_dict("records"))}
        for rule, count in counts.items():
            if rule in predicted:
                count["hits" if rule in observed else "false_alarms"] += 1
            else:
                count["misses" if rule in observed else "correct_negatives"] += 1
    results = {rule: {key: counter[key] for key in ("hits", "false_alarms", "misses", "correct_negatives")}
               for rule, counter in counts.items()}
    manifest = ROOT / "models/registry/current.json"
    write_json(ROOT / "docs/model_comparison/alert_replay.json", {
        "method": "One complete 24-hour window every seven days. An event means at least one threshold crossing anywhere in the window.",
        "reference": "Faisalabad ERA5 and CAMS archive estimates",
        "issue_times": list(cutoffs.astype(str)),
        "registry_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "source_sha256": {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob("*/response.json")},
        "results": results})
    print(json.dumps(results))


if __name__ == "__main__":
    main()
