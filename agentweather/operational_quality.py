"""Measure forecasts saved before their target hour against subsequently available data."""
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .alerts import RULES, detect
from .data import METRICS


def matched_performance(states, raw, as_of):
    earliest = {}
    for state in sorted(states, key=lambda record: record["created_at"]):
        if state.get("mode") == "experimental_live_model_estimates" and state.get("forecasts"):
            earliest.setdefault(state["forecasts"][0]["issue_time"], state)
    report = {"distinct_issue_hours": len(earliest), "sources": {}}
    for source, data in raw.groupby("source_kind"):
        if source == "recent_cached_provider_estimates":
            continue
        data = data.copy()
        data.index = pd.to_datetime(data.event_time, unit="ms", utc=True)
        data["available"] = pd.to_datetime(data.available_at, unit="ms", utc=True)
        errors = defaultdict(list)
        alert_counts = defaultdict(Counter)
        unique_hours = set()
        complete = 0
        for state in earliest.values():
            rows = state["forecasts"]
            created = pd.Timestamp(state["created_at"])
            reference_rows = []
            for row in rows:
                hour = pd.Timestamp(row["target_time"])
                if hour not in data.index or not created < hour <= as_of:
                    continue
                obs = data.loc[hour]
                if obs.available < hour or obs.available > as_of:
                    continue
                if obs[["us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m", "uv_index", "wind_speed_10m", "wind_direction_10m"]].isna().any():
                    continue
                unique_hours.add(hour)
                ref = {**obs.to_dict(), "target_time": hour.isoformat(), "rain_probability": float(obs.precipitation > .1)}
                reference_rows.append(ref)
                for metric in METRICS:
                    error = row[metric] - ref[metric]
                    if metric == "wind_direction_10m":
                        if obs.wind_speed_10m < .5:
                            continue
                        error = (error + 180) % 360 - 180
                    errors[metric, row["horizon"]].append(error)
            if len(reference_rows) == len(rows) == 24:
                complete += 1
                forecasted = {a["id"] for a in detect(rows)}
                observed = {a["id"] for a in detect(reference_rows)}
                for metric, op, threshold, *_ in RULES:
                    rule = f"{metric}:{op}:{threshold}"
                    outcome = ("hit" if rule in observed else "false_alarm") if rule in forecasted else ("miss" if rule in observed else "correct_negative")
                    alert_counts[rule][outcome] += 1
        scores = []
        for (metric, lead), values in sorted(errors.items()):
            e = np.asarray(values)
            row = {"metric": metric, "lead": lead, "n": len(e), "mae": float(abs(e).mean()), "rmse": float(np.sqrt(np.mean(e**2)))}
            if metric == "rain_probability":
                row["brier"] = float(np.mean(e**2))
            scores.append(row)
        report["sources"][source] = {"distinct_target_hours": len(unique_hours), "complete_alert_windows": complete,
                                    "alert_counts": dict(alert_counts), "scores": scores}
    return report
