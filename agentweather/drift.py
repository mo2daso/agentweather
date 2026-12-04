"""Data drift and matured prediction-error checks, including insufficient-data state."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .data import METRICS


def data_drift(reference, recent, threshold=.25, minimum=48):
    rows = []
    for column in reference.columns:
        a, b = reference[column].dropna().to_numpy(), recent[column].dropna().to_numpy()
        if len(a) < minimum or len(b) < minimum:
            rows.append({"metric": column, "type": "data", "score": None, "threshold": threshold, "action": "insufficient_data"})
            continue
        score = float(ks_2samp(a, b).statistic)
        rows.append({"metric": column, "type": "data", "score": score, "threshold": threshold,
                     "action": "request_training" if score > threshold else "none"})
    return rows


def model_drift(ledger, observations, validation_rmse, minimum=24, ratio=1.5, mode=None):
    joined = {metric: [] for metric in METRICS}
    seen = set()
    # Use only +24h forecasts so errors match the registry comparison horizon.
    for event in ledger.events("forecast", limit=10000):
        if mode is not None and event.get("mode", "retrospective") != mode:
            continue
        if event.get("horizon") != 24:
            continue
        timestamp = pd.Timestamp(event["target_time"])
        if timestamp not in observations.index:
            continue
        metric = event["metric"]
        pair = (metric, event.get("issue_time", event["target_time"]), event["target_time"])
        if pair in seen:
            continue
        seen.add(pair)
        if metric == "wind_direction_10m" and observations.loc[timestamp, "wind_speed_10m"] < .5:
            continue
        source = observations.loc[timestamp, "precipitation" if metric == "rain_probability" else metric]
        if not np.isfinite(source):
            continue
        actual = float(source > .1) if metric == "rain_probability" else source
        error = event["prediction"]-actual
        if metric == "wind_direction_10m":
            error = (error+180) % 360-180
        reference = event.get("validation_rmse", validation_rmse.get(metric))
        if reference is not None and reference > 0:
            joined[metric].append(float(error)/reference)
    rows = []
    for metric, errors in joined.items():
        reference = validation_rmse.get(metric)
        if len(errors) < minimum:
            action, score = "insufficient_data", None
        else:
            # Normalize by each forecast's own model-version validation reference.
            score = float(np.sqrt(np.mean(np.square(errors))))
            action = "request_training" if score > ratio else "none"
        rows.append({"metric": metric, "type": "model", "score": score, "threshold": ratio,
                     "action": action, "matched_forecasts": len(errors)})
    return rows
