"""Measure forecasts saved before their target hour against subsequently available data."""
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .alerts import RULES, detect
from .data import METRICS


def reference_as_of(data, as_of):
    """Keep one version per target hour, using only references available by the cutoff."""
    data = data.copy()
    data.index = pd.to_datetime(data.event_time, unit="ms", utc=True)
    available = pd.to_datetime(data.available_at, unit="ms", utc=True)
    data = data.loc[(available >= data.index) & (available <= as_of)]
    data = data.sort_values("available_at", kind="stable")
    return data.loc[~data.index.duplicated(keep="last")]


def matched_performance(states, raw, as_of):
    earliest = {}
    for state in sorted(states, key=lambda record: record["created_at"]):
        if state.get("mode") == "experimental_live_model_estimates" and state.get("forecasts"):
            earliest.setdefault(state["forecasts"][0]["issue_time"], state)
    report = {"distinct_issue_hours": len(earliest), "sources": {}}
    for source, data in raw.groupby("source_kind"):
        if source == "recent_cached_provider_estimates":
            continue
        data = reference_as_of(data, as_of)
        errors = defaultdict(list)
        rain_errors = defaultdict(list)
        alert_counts = defaultdict(Counter)
        hourly_alerts = defaultdict(Counter)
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
                ref = {**obs.to_dict(), "target_time": hour.isoformat(),
                       "rain_probability": float(obs.precipitation > .1) if pd.notna(obs.precipitation) else np.nan}
                if all(np.isfinite(ref[metric]) for metric, *_ in RULES):
                    reference_rows.append(ref)
                for metric, op, threshold, *_ in RULES:
                    if not np.isfinite(ref[metric]):
                        continue
                    predicted, observed = row[metric], ref[metric]
                    if op == "high":
                        warned, occurred = predicted >= threshold, observed >= threshold
                    else:
                        warned, occurred = predicted <= threshold, observed <= threshold
                    outcome = ("hit" if occurred else "false_alarm") if warned else ("miss" if occurred else "correct_negative")
                    hourly_alerts[(f"{metric}:{op}:{threshold}", row["horizon"])][outcome] += 1
                for metric in METRICS:
                    if not np.isfinite(ref[metric]):
                        continue
                    error = row[metric] - ref[metric]
                    if metric == "wind_direction_10m":
                        if not np.isfinite(obs.wind_speed_10m) or obs.wind_speed_10m < .5:
                            continue
                        error = (error + 180) % 360 - 180
                    unique_hours.add(hour)
                    errors[metric, row["horizon"]].append(error)
                    if metric == "precipitation":
                        group = "wet" if ref[metric] > 0.1 else "dry_or_trace"
                        rain_errors[row["horizon"], group].append(error)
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
            if metric == "precipitation":
                for group in ("wet", "dry_or_trace"):
                    subset = np.asarray(rain_errors[lead, group])
                    row[group] = {
                        "n": len(subset),
                        "mae": float(np.abs(subset).mean()) if subset.size else None,
                        "rmse": float(np.sqrt(np.mean(subset**2))) if subset.size else None,
                    }
            scores.append(row)
        report["sources"][source] = {"distinct_target_hours": len(unique_hours), "complete_alert_windows": complete,
                                    "alert_counts": dict(alert_counts), "scores": scores,
                                    "hourly_alert_counts": [
                                        {"rule": rule, "lead": lead, **outcomes}
                                        for (rule, lead), outcomes in sorted(hourly_alerts.items())]}
    return report
