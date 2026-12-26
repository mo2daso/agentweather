"""Issue-time GFS wind references for Faisalabad, verified against the NOAA archive."""
import gzip
import json
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import requests

from .common import ROOT, write_json
from scripts.collect_sample import LATITUDE, LONGITUDE

ARCHIVE = ROOT / "docs/model_comparison/faisalabad_gfs_wind.json.gz"
CACHE = ROOT / "data/live/provider-cache/gfs"
ENDPOINT = "https://single-runs-api.open-meteo.com/v1/forecast"
NOAA = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"


def cycle_for(issue):
    return (pd.Timestamp(issue).tz_convert("UTC") - pd.Timedelta(hours=12)).normalize()


def verified_cycle(payload, published, cycle):
    hours = pd.to_datetime(payload["hourly"]["time"], utc=True)
    if (payload.get("utc_offset_seconds") != 0 or payload["hourly_units"]["wind_direction_10m"] != "°"
            or not hours.equals(pd.date_range(cycle, periods=72, freq="h"))):
        raise ValueError("GFS units or run timeline do not match the requested cycle")
    # Include the neighboring forecast steps used for temporal interpolation.
    release = max(pd.Timestamp(published[f"{h:03d}"]) for h in range(11, 61))
    wind = np.asarray(payload["hourly"]["wind_direction_10m"][12:60], dtype=float)
    if wind.shape != (48,) or not np.isfinite(wind).all() or np.any((wind < 0) | (wind > 360)):
        raise ValueError("Incomplete GFS direction forecast")
    return {"cycle": cycle.isoformat(), "available": release.isoformat(), "wind": wind.tolist()}


def fetch_cycle(cycle):
    date = cycle.strftime("%Y%m%d")
    prefix = f"gfs.{date}/00/atmos/gfs.t00z.pgrb2.0p25.f"
    inventory = requests.get(NOAA, params={"list-type": 2, "prefix": prefix, "max-keys": 145}, timeout=12)
    inventory.raise_for_status()
    xml = ElementTree.fromstring(inventory.content)
    published = {node.findtext("{*}Key")[len(prefix):]: node.findtext("{*}LastModified")
                 for node in xml.findall("{*}Contents")}
    response = requests.get(ENDPOINT, params={"latitude": LATITUDE, "longitude": LONGITUDE,
        "models": "gfs_global", "hourly": "wind_direction_10m", "forecast_days": 3,
        "timezone": "UTC", "run": cycle.strftime("%Y-%m-%dT00:00")}, timeout=18)
    response.raise_for_status()
    return verified_cycle(response.json(), published, cycle)


def references(issues, archive=None):
    issues = pd.DatetimeIndex(issues).tz_convert("UTC")
    cycles = (issues - pd.Timedelta(hours=12)).normalize()
    values = np.full((len(issues), 24), np.nan)
    provenance = {}
    for cycle in cycles.unique():
        day = cycle.strftime("%Y-%m-%d")
        path = CACHE / (day + ".json")
        try:
            record = (archive or {}).get(day)
            if record is None and path.is_file():
                record = json.loads(path.read_text(encoding="utf-8"))
            if record is None:
                record = fetch_cycle(cycle)
                write_json(path, record)
            if pd.Timestamp(record["cycle"]) != cycle:
                raise ValueError("Cached GFS cycle mismatch")
            positions = np.flatnonzero((cycles == cycle) & (issues >= pd.Timestamp(record["available"])))
            wind = np.asarray(record["wind"], dtype=float)
            if wind.shape != (48,) or not np.isfinite(wind).all() or np.any((wind < 0) | (wind > 360)):
                raise ValueError("Invalid GFS direction cache")
            offsets = ((issues[positions] - cycle) // pd.Timedelta(hours=1)).to_numpy()
            values[positions] = wind[offsets[:, None] + np.arange(1, 25) - 12]
            provenance[day] = {k: record[k] for k in ("cycle", "available")}
        except (requests.RequestException, KeyError, ValueError, OSError, ElementTree.ParseError) as exc:
            provenance[day] = {"cycle": cycle.isoformat(), "fallback": type(exc).__name__}
    return values, provenance


def evaluation_reference(issues):
    with gzip.open(ARCHIVE, "rt", encoding="utf-8") as stream:
        archive = json.load(stream)
    values, _ = references(issues, archive)
    if not np.isfinite(values).all():
        raise ValueError("Paired training evaluation requires complete verified GFS runs")
    return values


def blend_wind(base, reference, weight):
    arc = (reference - base + 180) % 360 - 180
    return np.where(np.isfinite(reference), (base + weight * arc) % 360, base)

def reference_for_frame(frame):
    issue = frame.index[-1]
    previous = frame.attrs.get("gfs_wind")
    if previous and previous["issue"] == issue.isoformat():
        return previous
    if cycle_for(issue) >= pd.Timestamp("2026-04-02", tz="UTC"):
        values, provenance = references([issue])
        item = next(iter(provenance.values()))
        available = bool(np.isfinite(values).all())
        result = {**item, "issue": issue.isoformat(), "applied": available,
                  "directions": values[0].tolist() if available else []}
    else:
        result = {"issue": issue.isoformat(), "applied": False, "fallback": "outside_archive", "directions": []}
    frame.attrs["gfs_wind"] = result
    return result
