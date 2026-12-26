"""Current-data publication and display must fail closed on stale or invalid data."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd

from agentweather.presentation import validate_forecast, snapshot_status, feature_label
from agentweather.ingest import align_payload, EXPECTED_UNITS
from agentweather import ingest


def forecast_rows():
    issue = pd.Timestamp("2026-12-04T10:00Z")
    return [{"issue_time": issue.isoformat(), "target_time": (issue+pd.Timedelta(hours=h)).isoformat(), "horizon": h,
             "us_aqi": 150., "temperature_2m": 20., "precipitation": 0., "relative_humidity_2m": 50.,
             "uv_index": 1., "wind_speed_10m": 2., "wind_direction_10m": 359., "rain_probability": .1} for h in range(1, 25)]


class CurrentForecastTests(unittest.TestCase):
    def test_valid_current_targets_publish_and_report_current_status(self):
        rows = forecast_rows()
        validate_forecast(rows, "2026-12-04T10:30Z")
        self.assertEqual(snapshot_status({"mode": "experimental_live_model_estimates", "forecasts": rows}, "2026-12-04T10:30Z")[0], "current")

    def test_expired_targets_are_stale_even_when_issue_is_less_than_two_hours_old(self):
        rows = forecast_rows()
        with self.assertRaisesRegex(ValueError, "elapsed"):
            validate_forecast(rows, "2026-12-04T11:01Z")
        self.assertEqual(snapshot_status({"mode": "experimental_live_model_estimates", "forecasts": rows}, "2026-12-04T11:01Z")[0], "stale")

    def test_bad_horizons_missing_hours_and_invalid_probabilities_are_rejected(self):
        for kind in ("short", "duplicate", "probability", "infinity", "horizon"):
            rows = forecast_rows()
            if kind == "short":
                rows.pop()
            elif kind == "duplicate":
                rows[1]["target_time"] = rows[0]["target_time"]
            elif kind == "probability":
                rows[0]["rain_probability"] = 7.5
            elif kind == "infinity":
                rows[0]["us_aqi"] = float("inf")
            else:
                rows[1]["horizon"] = 24
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                validate_forecast(rows)

    def test_historical_snapshot_never_becomes_current_from_recent_run_date(self):
        state = {"mode": "retrospective", "created_at": "2026-12-04T10:30Z", "forecasts": forecast_rows()}
        self.assertEqual(snapshot_status(state, "2026-12-04T10:30Z")[0], "historical")

    def test_human_feature_names_explain_lags_and_averages(self):
        self.assertEqual(feature_label("us_aqi_lag_24h"), "US AQI: 24h earlier")
        self.assertEqual(feature_label("temperature_2m_mean_24h"), "Temperature: recent 24h average")


class SourceValidationTests(unittest.TestCase):
    def test_each_retrieval_preserves_raw_sources_and_excludes_future_inputs(self):
        index = pd.date_range(pd.Timestamp.now(tz="UTC").floor("h")-pd.Timedelta(hours=220), periods=245, freq="h")
        def fetch(url):
            fields = ingest.prep.FIELDS[:5] if "wind_speed_unit" in url else ["us_aqi", "pm2_5", "pm10", "uv_index"]
            return {"utc_offset_seconds": 0, "latitude": 31.4, "longitude": 73.1,
                    "hourly_units": {field: EXPECTED_UNITS[field] for field in fields},
                    "hourly": {"time": index.strftime("%Y-%m-%dT%H:%M").tolist(), **{field: [1.]*len(index) for field in fields}}}
        with tempfile.TemporaryDirectory() as folder, patch.object(ingest, "ROOT", Path(folder)), patch.object(ingest, "fetch_json", side_effect=fetch):
            observations, first = ingest.collect_live()
            _, second = ingest.collect_live()
            self.assertEqual(len(observations), 221)
            self.assertLessEqual(observations.index[-1], pd.Timestamp.now(tz="UTC"))
            self.assertNotEqual(first[0]["response_file"], second[0]["response_file"])
            self.assertEqual(len(first[0]["wind_reference"]), 24)
            self.assertTrue(all(pd.Timestamp(t) > observations.index[-1] for t in first[0]["wind_reference"]))
            for item in first+second:
                raw = Path(folder)/item["response_file"]
                self.assertEqual(hashlib.sha256(raw.read_bytes()).hexdigest(), item["response_sha256"])
                self.assertEqual(len(json.loads(raw.read_text())["hourly"]["time"]), 245)

    def payload(self):
        return {"utc_offset_seconds": 0, "hourly_units": {"temperature_2m": EXPECTED_UNITS["temperature_2m"]},
                "hourly": {"time": ["2026-12-04T09:00", "2026-12-04T10:00"], "temperature_2m": [19., 20.]}}

    def test_source_units_alignment_and_missing_measurements(self):
        payload = self.payload()
        payload["hourly"]["temperature_2m"][0] = None
        result = align_payload(payload, ["temperature_2m"])
        self.assertTrue(pd.isna(result.iloc[0, 0]))
        self.assertEqual(result.index.tz.zone if hasattr(result.index.tz, "zone") else str(result.index.tz), "UTC")

    def test_quota_recovery_preserves_capture_time_and_rejects_expired_inputs(self):
        cutoff = pd.Timestamp("2026-12-04T10:00Z")
        captured = "2026-12-04T09:05:00+00:00"
        args = ("weather-url", ["temperature_2m"], "weather", cutoff)
        with tempfile.TemporaryDirectory() as folder, patch.object(ingest, "ROOT", Path(folder)), patch.dict(ingest.os.environ, {"CACHE_PROVIDER_RESPONSES": "true"}):
            with patch.object(ingest, "fetch_json", return_value=self.payload()), patch.object(ingest, "now_utc", return_value=captured):
                ingest.provider_response(*args)
            with patch.object(ingest, "fetch_json", side_effect=ValueError("HTTP 429: daily limit")):
                with patch.object(ingest, "now_utc", return_value=cutoff.isoformat()):
                    self.assertEqual(ingest.provider_response(*args), (self.payload(), captured, True))
                with patch.object(ingest, "now_utc", return_value=(cutoff + pd.Timedelta(hours=6)).isoformat()):
                    with self.assertRaisesRegex(ValueError, "HTTP 429"):
                        ingest.provider_response(*args)

    def test_changed_units_invalid_timestamps_and_booleans_fail(self):
        for kind in ("unit", "duplicate", "half_hour", "boolean", "provider_error"):
            payload = self.payload()
            if kind == "unit":
                payload["hourly_units"]["temperature_2m"] = "F"
            elif kind == "duplicate":
                payload["hourly"]["time"][1] = payload["hourly"]["time"][0]
            elif kind == "half_hour":
                payload["hourly"]["time"][0] = "2026-12-04T09:30"
            elif kind == "boolean":
                payload["hourly"]["temperature_2m"][0] = True
            else:
                payload["error"] = True
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                align_payload(payload, ["temperature_2m"])


if __name__ == "__main__":
    unittest.main()
