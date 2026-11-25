"""One causal feature transformation for historical and online records."""
import hashlib
import json

import numpy as np
import pandas as pd

from scripts import prepare_forecasting as prep
from .common import ROOT

METRICS = ["us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m",
           "uv_index", "wind_speed_10m", "wind_direction_10m", "rain_probability"]
INPUT_COLUMNS = [f"{field}_now" for field in prep.SCALARS] + [
    "wind_direction_sin_now", "wind_direction_cos_now", "issue_hour_sin", "issue_hour_cos",
    "issue_month_sin", "issue_month_cos"]


def load_history():
    digest = hashlib.sha256(prep.DATA.read_bytes()).hexdigest()
    audit = json.loads((ROOT / "docs/audit_2023_2025/summary.json").read_text())
    if digest != audit["joined_dataset_sha256"]:
        raise ValueError("History differs from its audit")
    return prep.normalize(pd.read_csv(prep.DATA)), digest


def features_for(frame, fill_hours=0):
    """Forward-fill at most two hours; never fill rain or look into the future."""
    if not 0 <= fill_hours <= 2:
        raise ValueError("Only 0-2 hours of causal filling is allowed")
    cleaned = frame.copy(deep=True)
    if fill_hours:
        columns = [c for c in cleaned if c != "precipitation"]
        cleaned[columns] = cleaned[columns].ffill(limit=fill_hours)
    flags = frame.isna() & cleaned.notna()
    return prep.make_features(cleaned), flags


def encoded_observations(frame):
    direction = np.deg2rad(frame["wind_direction_10m"] % 360)
    values = frame[METRICS[:6]].copy()
    values["direction_sin"], values["direction_cos"] = np.sin(direction), np.cos(direction)
    values["rain_event"] = (frame["precipitation"] > prep.RAIN_THRESHOLD).astype(float).where(frame["precipitation"].notna())
    return values


def horizon_targets(frame):
    values = encoded_observations(frame)
    return np.stack([values.shift(-h).to_numpy() for h in range(1, 25)], axis=1)


def decode(values):
    result = np.empty((*values.shape[:-1], 8), dtype=float)
    result[..., :6] = values[..., :6]
    for column in (0, 2, 4, 5):
        result[..., column] = np.maximum(result[..., column], 0)
    result[..., 3] = np.clip(result[..., 3], 0, 100)
    result[..., 6] = np.degrees(np.arctan2(values[..., 6], values[..., 7])) % 360
    result[..., 7] = np.clip(values[..., 8], 0, 1)
    return result


def seasonal_naive(frame, positions):
    values = encoded_observations(frame).to_numpy()
    return decode(np.stack([values[np.asarray(positions) + h - 24] for h in range(1, 25)], axis=1))


def sequence_array(features):
    x = features[INPUT_COLUMNS].to_numpy(dtype=np.float32)
    # View with a leading 23-row warmup so position t ends at t, never t+1.
    sequences = np.full((len(x), 24, x.shape[1]), np.nan, dtype=np.float32)
    sequences[23:] = np.lib.stride_tricks.sliding_window_view(x, 24, axis=0).transpose(0, 2, 1)
    return sequences


def calendar(index):
    local = index.tz_convert("Asia/Karachi")
    hour = local.hour.to_numpy() / 24
    year = (local.dayofyear.to_numpy()-1 + hour) / 365.25
    return np.column_stack([np.ones(len(index)), np.sin(2*np.pi*hour), np.cos(2*np.pi*hour),
                            np.sin(4*np.pi*hour), np.cos(4*np.pi*hour), np.sin(2*np.pi*year), np.cos(2*np.pi*year)])
