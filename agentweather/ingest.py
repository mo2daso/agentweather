"""Fetch currently available model estimates without using future valid times."""
from urllib.parse import urlencode
import hashlib
import uuid
import json
import os

import pandas as pd

from scripts.collect_sample import LATITUDE, LONGITUDE, fetch_json
from scripts import prepare_forecasting as prep
from .common import ROOT, now_utc, write_json

EXPECTED_UNITS = {"temperature_2m": "\u00b0C", "relative_humidity_2m": "%", "precipitation": "mm",
                  "wind_speed_10m": "m/s", "wind_direction_10m": "\u00b0", "us_aqi": "USAQI",
                  "pm2_5": "\u03bcg/m\u00b3", "pm10": "\u03bcg/m\u00b3", "uv_index": ""}


def align_payload(payload, fields):
    if payload.get("error"):
        raise ValueError("Provider returned an error response")
    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("Expected UTC provider response")
    hourly = payload.get("hourly", {})
    index = pd.to_datetime(hourly.get("time", []), utc=True)
    if len(index) == 0 or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError("Provider timeline is empty, duplicated, or unsorted")
    if index.isna().any() or not index.equals(index.floor("h")):
        raise ValueError("Provider timestamps must be present and on exact hours")
    for field in fields:
        if len(hourly.get(field, [])) != len(index):
            raise ValueError(f"Misaligned provider field {field}")
        if payload.get("hourly_units", {}).get(field) != EXPECTED_UNITS[field]:
            raise ValueError(f"Unexpected or missing unit for {field}")
        if any(isinstance(value, bool) for value in hourly[field]):
            raise ValueError(f"Unexpected boolean measurement for {field}")
    return pd.DataFrame({field: hourly[field] for field in fields}, index=index)


def provider_response(url, fields, name, cutoff):
    cache = ROOT / "data/live/provider-cache" / (name + ".json")
    enabled = os.getenv("CACHE_PROVIDER_RESPONSES") == "true"
    try:
        payload = fetch_json(url)
    except ValueError as error:
        transient = str(error).startswith(("HTTP 429:", "HTTP 500:", "HTTP 502:", "HTTP 503:", "HTTP 504:", "Could not reach data source:"))
        if not enabled or not transient or not cache.exists():
            raise
        record = json.loads(cache.read_text(encoding="utf-8"))
        age = pd.Timestamp(now_utc()) - pd.Timestamp(record["retrieved_at"])
        if record["url"] != url or not pd.Timedelta(0) <= age <= pd.Timedelta(hours=6):
            raise
        if cutoff not in align_payload(record["payload"], fields).index:
            raise
        return record["payload"], record["retrieved_at"], True
    retrieved = now_utc()
    if enabled:
        align_payload(payload, fields)
        write_json(cache, {"url": url, "retrieved_at": retrieved, "payload": payload})
    return payload, retrieved, False


def collect_live():
    cutoff = pd.Timestamp.now(tz="UTC").floor("h")
    snapshot_id = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%S%fZ")+"_"+uuid.uuid4().hex[:8]
    folder = ROOT/"data/live/snapshots"/snapshot_id
    common = {"latitude": LATITUDE, "longitude": LONGITUDE, "timezone": "UTC", "past_days": 10, "forecast_days": 2}
    weather_fields = prep.FIELDS[:5]
    air_fields = ["us_aqi", "pm2_5", "pm10", "uv_index"]
    sources = [("weather", "https://api.open-meteo.com/v1/forecast", weather_fields, {"wind_speed_unit": "ms", "forecast_days": 2}),
               ("air_quality", "https://air-quality-api.open-meteo.com/v1/air-quality", air_fields, {})]
    frames, manifest = [], []
    for name, endpoint, fields, options in sources:
        requested = [*fields, "weather_code", "is_day"] if name == "weather" else fields
        url = endpoint + "?" + urlencode({**common, "hourly": ",".join(requested), **options})
        payload, retrieved_at, reused = provider_response(url, fields, name, cutoff)
        raw_path = folder/f"{name}.json"
        write_json(raw_path, payload)
        frames.append(align_payload(payload, fields))
        manifest.append({"source": name, "url": url, "retrieved_at": retrieved_at,
                         "reused_capture": reused, "kind": "currently available forecast-model estimates, including past valid times",
                         "response_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
                         "response_file": raw_path.relative_to(ROOT).as_posix(),
                         "units": payload.get("hourly_units"), "coordinates": [payload.get("latitude"), payload.get("longitude")]})
        if name == "weather":
            from .weather_scene import issue_conditions
            manifest[-1]["conditions"] = issue_conditions(payload, cutoff)
    combined = frames[0].join(frames[1], how="outer").loc[lambda x: x.index <= cutoff]
    if combined.empty or combined.index[-1] != cutoff:
        raise ValueError("Provider did not return the current hourly feature cutoff")
    raw = combined.reset_index(names="timestamp_utc")
    raw["city"] = "Faisalabad"
    observations = prep.normalize(raw)
    if len(observations) < 192:
        raise ValueError("Provider history is too short for the required feature window")
    observations.attrs["source_kind"] = "current_forecast_API_estimates"
    if any(source["reused_capture"] for source in manifest):
        observations.attrs["source_kind"] = "recent_cached_provider_estimates"
        observations.attrs["observed_until"] = min(pd.Timestamp(source["retrieved_at"]) for source in manifest)
    directions = frames[0]["wind_direction_10m"].dropna()
    future = directions.loc[(directions.index > max(cutoff, pd.Timestamp(manifest[0]["retrieved_at"]))) &
                            (directions.index <= cutoff + pd.Timedelta(hours=24)) & directions.between(0, 360)]
    manifest[0]["wind_reference"] = {hour.isoformat(): float(value) for hour, value in future.items()}
    record = {"snapshot_id": snapshot_id, "sources": manifest, "cutoff": cutoff.isoformat(),
              "rows": len(observations), "missing_by_field": observations.isna().sum().to_dict(),
              "availability_caveat": "Retrieved snapshots are available now; their past values do not prove historical issue-time availability"}
    write_json(folder/"manifest.json", record)
    write_json(ROOT / "data/live/manifest.json", record)
    return observations, manifest


if __name__ == "__main__":
    observations, manifest = collect_live()
    check = {"retrieved_at": now_utc(), "rows": len(observations), "first": observations.index[0].isoformat(),
             "last": observations.index[-1].isoformat(), "missing_by_field": observations.isna().sum().to_dict(),
             "sources": manifest, "status": "collection_check_only_not_live_model_validation"}
    write_json(ROOT / "docs/live_collection_check.json", check)
    print(f"Collected {len(observations)} currently available hourly records; source compatibility remains unvalidated")
