"""Fetch currently available model estimates without using future valid times."""
from urllib.parse import urlencode

import pandas as pd

from scripts.collect_sample import LATITUDE, LONGITUDE, fetch_json
from scripts import prepare_forecasting as prep
from .common import ROOT, now_utc, write_json


def align_payload(payload, fields):
    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("Expected UTC provider response")
    hourly = payload.get("hourly", {})
    index = pd.to_datetime(hourly.get("time", []), utc=True)
    if len(index) == 0 or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Provider timeline is empty, duplicated, or unsorted")
    for field in fields:
        if len(hourly.get(field, [])) != len(index):
            raise ValueError(f"Misaligned provider field {field}")
    return pd.DataFrame({field: hourly[field] for field in fields}, index=index)


def collect_live():
    cutoff = pd.Timestamp.now(tz="UTC").floor("h")
    common = {"latitude": LATITUDE, "longitude": LONGITUDE, "timezone": "UTC", "past_days": 10, "forecast_days": 1}
    weather_fields = prep.FIELDS[:5]
    air_fields = ["us_aqi", "pm2_5", "pm10", "uv_index"]
    sources = [("weather", "https://api.open-meteo.com/v1/forecast", weather_fields, {"wind_speed_unit": "ms"}),
               ("air_quality", "https://air-quality-api.open-meteo.com/v1/air-quality", air_fields, {})]
    frames, manifest = [], []
    for name, endpoint, fields, options in sources:
        url = endpoint + "?" + urlencode({**common, "hourly": ",".join(fields), **options})
        payload = fetch_json(url)
        retrieved_at = now_utc()
        write_json(ROOT / "data/live" / f"{name}.json", payload)
        frames.append(align_payload(payload, fields))
        manifest.append({"source": name, "url": url, "retrieved_at": retrieved_at,
                         "kind": "currently available forecast-model estimates, including past valid times",
                         "units": payload.get("hourly_units"), "coordinates": [payload.get("latitude"), payload.get("longitude")]})
    combined = frames[0].join(frames[1], how="outer").loc[lambda x: x.index <= cutoff]
    if combined.empty or combined.index[-1] != cutoff:
        raise ValueError("Provider did not return the current hourly feature cutoff")
    raw = combined.reset_index(names="timestamp_utc")
    raw["city"] = "Faisalabad"
    observations = prep.normalize(raw)
    observations.attrs["source_kind"] = "current_forecast_API_estimates"
    write_json(ROOT / "data/live/manifest.json", {"sources": manifest, "cutoff": cutoff.isoformat(),
               "availability_caveat": "Retrieved snapshots are available now; their past values do not prove historical issue-time availability"})
    return observations, manifest


if __name__ == "__main__":
    observations, manifest = collect_live()
    check = {"retrieved_at": now_utc(), "rows": len(observations), "first": observations.index[0].isoformat(),
             "last": observations.index[-1].isoformat(), "missing_by_field": observations.isna().sum().to_dict(),
             "sources": manifest, "status": "collection_check_only_not_live_model_validation"}
    write_json(ROOT / "docs/live_collection_check.json", check)
    print(f"Collected {len(observations)} currently available hourly records; source compatibility remains unvalidated")
