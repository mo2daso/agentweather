"""Causal alignment, agent persistence, failure handling, and drift safeguards."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd

from agentweather import alerts, data, drift, llm
from agentweather.common import write_json
from agentweather.ledger import Ledger
from agentweather.train import register
from scripts import prepare_forecasting as prep


def sample_frame(periods=240):
    index = pd.date_range("2024-01-01", periods=periods, freq="h", tz="UTC")
    frame = pd.DataFrame({field: np.ones(periods, dtype=float) for field in prep.FIELDS}, index=index)
    frame["temperature_2m"] = np.arange(periods, dtype=float)
    frame["relative_humidity_2m"] = 50
    return frame


class AlignmentTests(unittest.TestCase):
    def test_all_targets_and_naive_forecasts_align_by_clock_hour(self):
        frame = sample_frame()
        targets = data.horizon_targets(frame)
        baseline = data.seasonal_naive(frame, [50])
        self.assertEqual(targets[50, 0, 1], 51)
        self.assertEqual(targets[50, 23, 1], 74)
        self.assertEqual(baseline[0, 0, 1], 27)
        self.assertEqual(baseline[0, 23, 1], 50)
        self.assertTrue(np.isnan(targets[-1]).all())

    def test_sequence_ends_at_issue_time(self):
        features, _ = data.features_for(sample_frame())
        sequences = data.sequence_array(features)
        column = data.INPUT_COLUMNS.index("temperature_2m_now")
        self.assertEqual(sequences[50, 0, column], 27)
        self.assertEqual(sequences[50, -1, column], 50)

    def test_causal_fill_is_bounded_and_never_fills_rain(self):
        frame = sample_frame()
        frame.loc[frame.index[200:203], ["temperature_2m", "precipitation"]] = np.nan
        features, flags = data.features_for(frame, fill_hours=2)
        self.assertEqual(features.loc[frame.index[201], "temperature_2m_now"], 199)
        self.assertTrue(np.isnan(features.loc[frame.index[202], "temperature_2m_now"]))
        self.assertTrue(np.isnan(features.loc[frame.index[200], "precipitation_now"]))
        self.assertEqual(int(flags["temperature_2m"].sum()), 2)
        self.assertEqual(int(flags["precipitation"].sum()), 0)


class LedgerAndLLMTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.ledger = Ledger(Path(self.temporary.name)/"ledger.sqlite")

    def test_idempotent_events_and_state_survive_restart(self):
        self.ledger.log("decision", {"action": "save"}, event_id="fixed")
        self.ledger.log("decision", {"action": "save"}, event_id="fixed")
        self.ledger.save("run", {"forecasts": [1]})
        restored = Ledger(self.ledger.path)
        self.assertEqual(len(restored.events()), 1)
        self.assertEqual(restored.state("run"), {"forecasts": [1]})

    def test_forecast_batch_rolls_back_if_a_prediction_is_invalid(self):
        with self.assertRaises(ValueError):
            self.ledger.log_forecasts([("one", {"prediction": 1.0}), ("two", {"prediction": float("nan")})])
        self.assertEqual(self.ledger.events("forecast"), [])
        records = [("one", {"prediction": 1.0}), ("two", {"prediction": 2.0})]
        self.ledger.log_forecasts(records)
        self.ledger.log_forecasts(records)
        self.assertEqual(len(self.ledger.events("forecast")), 2)

    def test_unconfigured_llm_has_explicit_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            result = llm.generate(self.ledger, "Report", {"report": "AQI 150"})
        self.assertEqual(result["report"], "AQI 150")
        self.assertEqual(self.ledger.events("llm_call")[0]["status"], "fallback_unconfigured")

    def test_failed_llm_is_logged_and_uses_fallback(self):
        def failing(*args, **kwargs):
            raise TimeoutError("simulated timeout")
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-secret", "GROQ_MODEL": "test"}):
            result = llm.generate(self.ledger, "Report", {"report": "AQI 150"}, requester=failing)
        self.assertEqual(result["report"], "AQI 150")
        self.assertEqual(len(self.ledger.events("failure")), 1)
        self.assertNotIn("test-secret", json.dumps(self.ledger.events()))

    def test_unsupported_llm_numbers_fail_validation(self):
        class Response:
            def raise_for_status(self):
                pass
            def json(self):
                return {"choices": [{"message": {"content": '{"report":"AQI 999"}'}}]}
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-secret", "GROQ_MODEL": "test"}):
            result = llm.generate(self.ledger, "Report", {"report": "AQI 150"}, requester=lambda *a, **k: Response())
        self.assertEqual(result["report"], "AQI 150")
        self.assertEqual(self.ledger.events("llm_call")[0]["status"], "fallback_failure")

    def test_llm_accepts_equivalent_decimal_formatting_and_preserves_sign(self):
        response = Mock()
        response.json.return_value = {"choices": [{"message": {"content": '{"report":"Humidity 100%, temperature −2 C"}'}}]}
        fallback = {"report": "Humidity 100.0%, temperature -2.0 C"}
        with patch.dict(os.environ, {"GROQ_API_KEY": "test", "GROQ_MODEL": "test"}):
            result = llm.generate(self.ledger, "Report", fallback, requester=Mock(return_value=response))
        self.assertEqual(result["report"], "Humidity 100%, temperature −2 C")
        self.assertNotEqual(llm.number_tokens("-2"), llm.number_tokens("2"))

    def test_provider_rejection_logs_safe_status_without_body(self):
        response = Mock(status_code=401)
        response.json.return_value = {"error": {"code": "invalid_api_key", "message": "sensitive detail"}}
        response.raise_for_status.side_effect = llm.requests.HTTPError(response=response)
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-secret", "GROQ_MODEL": "test"}):
            llm.generate(self.ledger, "Alert", {"public": "AQI 150"}, requester=Mock(return_value=response))
        self.assertEqual(self.ledger.events("failure")[0]["error"], "HTTP 401 (invalid_api_key)")
        self.assertNotIn("sensitive detail", json.dumps(self.ledger.events()))

    def test_restoring_cloud_records_does_not_duplicate_events(self):
        event = {"id": "one", "kind": "decision", "time": "2025-01-01T00:00Z", "action": "saved"}
        for _ in range(2):
            self.ledger.restore([event], [("run", '{"value":1}')])
        self.assertEqual(len(self.ledger.events()), 1)
        self.assertEqual(self.ledger.state("run")["value"], 1)


class HazardAndDriftTests(unittest.TestCase):
    def test_historical_forecasts_cannot_count_as_current_error_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder)/"test.sqlite")
            obs = sample_frame(24)
            for mode in (None, "retrospective", "experimental_live_model_estimates"):
                event = {"horizon": 24, "metric": "temperature_2m", "target_time": obs.index[0].isoformat(), "prediction": 10.}
                if mode:
                    event["mode"] = mode
                ledger.log("forecast", event)
            result = drift.model_drift(ledger, obs, {"temperature_2m": 1}, minimum=2, mode="experimental_live_model_estimates")
            temperature = next(row for row in result if row["metric"] == "temperature_2m")
            self.assertEqual(temperature["matched_forecasts"], 1)
            self.assertEqual(temperature["action"], "insufficient_data")

    def test_every_fixed_rule_includes_its_boundary(self):
        base = {"us_aqi": 50, "temperature_2m": 20, "precipitation": 0, "relative_humidity_2m": 50,
                "uv_index": 0, "wind_speed_10m": 1, "wind_direction_10m": 0, "target_time": "2025-01-01T01:00Z"}
        self.assertEqual(alerts.detect([base]), [])
        for metric, operator, boundary, _, _ in alerts.RULES:
            row = {**base, metric: boundary}
            with self.subTest(metric=metric, operator=operator):
                result = alerts.detect([row])
                self.assertTrue(any(alert["metric"] == metric and alert["operator"] == operator for alert in result))
        self.assertEqual(set(alerts.audience_text([])), {"public", "sensitive", "outdoor_workers"})
        for value, category in ((100, "Moderate"), (101, "Unhealthy for sensitive groups"),
                                (151, "Unhealthy"), (201, "Very unhealthy"), (301, "Hazardous")):
            self.assertEqual(alerts.aqi_category(value), category)
        severe = alerts.detect([{**base, "us_aqi": 339.46}])[0]
        self.assertIn("Hazardous", severe["title"])

    def test_data_drift_distinguishes_shift_and_insufficient_data(self):
        reference = pd.DataFrame({"x": np.arange(100)})
        same = drift.data_drift(reference, reference)
        shifted = drift.data_drift(reference, reference+1000)
        short = drift.data_drift(reference, reference.iloc[:2])
        self.assertEqual(same[0]["action"], "none")
        self.assertEqual(shifted[0]["action"], "request_training")
        self.assertEqual(short[0]["action"], "insufficient_data")

    def test_model_drift_uses_only_matured_matching_horizon(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder)/"test.sqlite")
            obs = sample_frame(72)
            for index in range(24):
                ledger.log("forecast", {"horizon": 24, "metric": "temperature_2m", "target_time": obs.index[index].isoformat(),
                                        "prediction": float(obs.iloc[index]["temperature_2m"]+10)})
            ledger.log("forecast", {"horizon": 24, "metric": "temperature_2m", "target_time": "2040-01-01T00:00Z", "prediction": 1000})
            result = drift.model_drift(ledger, obs, {"temperature_2m": 1})
            temperature = next(row for row in result if row["metric"] == "temperature_2m")
            self.assertEqual(temperature["matched_forecasts"], 24)
            self.assertEqual(temperature["score"], 10)
            self.assertEqual(temperature["action"], "request_training")

    def test_missing_rain_is_not_counted_as_dry_actual(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder)/"test.sqlite")
            obs = sample_frame(24)
            obs.loc[obs.index[0], "precipitation"] = np.nan
            ledger.log("forecast", {"horizon": 24, "metric": "rain_probability", "target_time": obs.index[0].isoformat(), "prediction": .9})
            result = drift.model_drift(ledger, obs, {"rain_probability": .1}, minimum=1)
            rain = next(row for row in result if row["metric"] == "rain_probability")
            self.assertEqual(rain["matched_forecasts"], 0)
            self.assertEqual(rain["action"], "insufficient_data")

    def test_duplicate_runs_do_not_inflate_matured_sample_count(self):
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder)/"test.sqlite")
            obs = sample_frame(24)
            for _ in range(3):
                ledger.log("forecast", {"horizon": 24, "metric": "temperature_2m", "target_time": obs.index[0].isoformat(),
                                        "prediction": 10., "validation_rmse": 2.})
            result = drift.model_drift(ledger, obs, {"temperature_2m": 1}, minimum=1)
            temperature = next(row for row in result if row["metric"] == "temperature_2m")
            self.assertEqual(temperature["matched_forecasts"], 1)
            self.assertEqual(temperature["score"], 5)


class RegistryTests(unittest.TestCase):
    def test_registry_requires_validation_improvement(self):
        with tempfile.TemporaryDirectory() as folder, patch("agentweather.train.ROOT", Path(folder)):
            directory = Path(folder)/"models/experiment"
            directory.mkdir(parents=True)
            rows = [{"horizon": 24, "metric": metric, "family": "ridge", "rmse": 1} for metric in data.METRICS]
            first = register({"input_sha256": "same", "scores": rows}, directory)
            second = register({"input_sha256": "same", "scores": [{**r, "rmse": 2} for r in rows]}, directory)
            self.assertTrue(all(row["action"] == "accept" for row in first["decisions"]))
            self.assertTrue(all(row["action"] == "retain_incumbent" for row in second["decisions"]))
            with self.assertRaisesRegex(ValueError, "identical source"):
                register({"input_sha256": "changed", "scores": rows}, directory)


class GraphTests(unittest.TestCase):
    def test_replay_key_separates_source_snapshots_and_modes(self):
        from agentweather import agents
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root/"models/registry/current.json", {"version": 1})
            ledger = Mock()
            ledger.state.return_value = {"saved": True}
            with patch.object(agents, "ROOT", root):
                for mode, source in [("retrospective", "a"), ("retrospective", "b"), ("experimental_live_model_estimates", "a"), ("retrospective", "a")]:
                    agents.run_graph(sample_frame(), ledger, mode=mode, source_id=source)
            keys = [call.args[0] for call in ledger.state.call_args_list]
            self.assertEqual(len(set(keys[:3])), 3)
            self.assertEqual(keys[0], keys[3])

    def test_four_nodes_execute_and_replay_is_idempotent(self):
        from agentweather import agents
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root/"models/registry/current.json", {"version": 1})
            ledger = Ledger(root/"ledger.sqlite")
            obs = sample_frame(240)
            rows = []
            for horizon in range(1, 25):
                rows.append({"issue_time": obs.index[-1].isoformat(), "target_time": (obs.index[-1]+pd.Timedelta(hours=horizon)).isoformat(),
                             "horizon": horizon, **{metric: 1.0 for metric in data.METRICS}})
            registry = {"status": "test", "selections": {metric: {"artifact": "models/test", "family": "ridge", "validation_rmse": 1} for metric in data.METRICS}}
            features = pd.DataFrame({"temperature_2m_now": np.ones(240)}, index=obs.index)
            with patch.object(agents, "ROOT", root), patch.object(agents, "forecast", return_value=(rows, registry, features, 0)), patch.object(agents.joblib, "load", return_value={"reference_features": features}), patch.dict(os.environ, {}, clear=True):
                state = agents.run_graph(obs, ledger)
                count = len(ledger.events())
                replay = agents.run_graph(obs, ledger)
            self.assertEqual(state, replay)
            self.assertEqual(len(ledger.events()), count)
            self.assertEqual({event["agent"] for event in ledger.events("decision")}, {"Forecast", "Alert", "Weather Report", "Drift"})
            self.assertEqual(len(ledger.events("forecast")), 24*8)
            self.assertTrue(all(row["action"] == "insufficient_data" for row in state["drift"] if row["type"] == "model"))


if __name__ == "__main__":
    unittest.main()
