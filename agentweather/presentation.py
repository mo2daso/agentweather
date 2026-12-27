"""Small, testable checks shared by publishing and the read-only dashboard."""
import numpy as np
import pandas as pd

LABELS = {"us_aqi": "US AQI", "temperature_2m": "Temperature (°C)", "precipitation": "Precipitation (mm/hour)",
          "rain_probability": "Rain chance (%)", "relative_humidity_2m": "Humidity (%)", "uv_index": "UV Index",
          "wind_speed_10m": "Wind speed (m/s)", "wind_direction_10m": "Wind direction (degrees from north)"}


def validate_forecast(rows, as_of=None):
    if len(rows) != 24:
        raise ValueError("A published forecast must contain exactly 24 hours")
    issues = pd.to_datetime([row["issue_time"] for row in rows], utc=True)
    targets = pd.to_datetime([row["target_time"] for row in rows], utc=True)
    if issues.isna().any() or targets.isna().any() or issues.nunique() != 1:
        raise ValueError("Forecast timestamps are invalid or issue times disagree")
    expected = pd.date_range(issues[0]+pd.Timedelta(hours=1), periods=24, freq="h")
    if not targets.as_unit("ns").equals(expected.as_unit("ns")) or [row["horizon"] for row in rows] != list(range(1, 25)):
        raise ValueError("Forecast targets must be the next 24 consecutive hours")
    for key in LABELS:
        values = np.asarray([row[key] for row in rows], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite forecast for {key}")
        if key != "temperature_2m" and (values < 0).any():
            raise ValueError(f"Negative forecast for {key}")
        upper = {"relative_humidity_2m": 100, "rain_probability": 1, "wind_direction_10m": 360}.get(key)
        if upper is not None and (values > upper).any():
            raise ValueError(f"Out-of-range forecast for {key}")
    if as_of is not None:
        now = pd.Timestamp(as_of)
        if now.tzinfo is None:
            raise ValueError("Publication time must be timezone-aware")
        if issues[0] > now or now-issues[0] > pd.Timedelta(hours=2) or targets[0] <= now:
            raise ValueError("Current forecast is stale or includes an elapsed target hour; rerun ingestion")


def snapshot_status(state, as_of=None):
    if state.get("mode") == "retrospective":
        return "historical", "Historical demonstration: these forecasts use archived inputs, not today's readings."
    try:
        rows = state["forecasts"]
        validate_forecast(rows)
        now = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now(tz="UTC")
        age = now - pd.Timestamp(rows[0]["issue_time"])
        scheduled_feed = state.get("cloud_status") in ("published_from_feature_store", "read_from_feature_store", "continuity_checkpoint")
        if scheduled_feed and pd.Timedelta(hours=1) <= age < pd.Timedelta(hours=2):
            return "awaiting", "Showing the previous hourly issue while the next forecast is due. Check the issue time below."
        validate_forecast(rows, now)
    except (ValueError, KeyError, TypeError):
        return "stale", "Update overdue. These saved forecasts are no longer a fresh 24-hour outlook."
    return "current", "Current-data model forecast. Live accuracy is still being evaluated."


def public_drift(rows):
    actions = {"insufficient_data": "Not enough matching data", "request_training": "Review requested", "none": "Below review threshold"}
    extra = {"pm2_5": "PM2.5", "pm10": "PM10", "wind_direction_sin": "Wind direction (sine component)", "wind_direction_cos": "Wind direction (cosine component)"}
    return pd.DataFrame([{"Measure": LABELS.get(row["metric"].removesuffix("_now"), extra.get(row["metric"].removesuffix("_now"), row["metric"].replace("_", " "))),
                          "Check": "Forecast error" if row["type"] == "model" else "Input distribution",
                          "Status": actions.get(row["action"], row["action"]),
                          "Score": row.get("score"), "Review threshold": row["threshold"]} for row in rows])


def feature_label(name):
    calendar = {"issue_month": "Input month", "target_month": "Forecast month", "target_month_cos": "Forecast month (cyclic component)"}
    if name in calendar:
        return calendar[name]
    names = {"temperature_2m": "Temperature", "relative_humidity_2m": "Humidity", "precipitation": "Precipitation",
             "wind_speed_10m": "Wind speed", "us_aqi": "US AQI", "pm2_5": "PM2.5", "pm10": "PM10", "uv_index": "UV Index"}
    for field, label in names.items():
        if name.startswith(field+"_"):
            suffix = name[len(field)+1:]
            if suffix == "now":
                return label+": latest input"
            if suffix.startswith("mean_"):
                return f"{label}: recent {suffix[5:]} average"
            if suffix.startswith("lag_"):
                return f"{label}: {suffix[4:]} earlier"
            if suffix.startswith("change_"):
                return f"{label}: change over {suffix[7:]}"
    return name.replace("_", " ")
