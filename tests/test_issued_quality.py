import unittest

import pandas as pd

from agentweather.operational_quality import matched_performance
from agentweather.wind_reference import summarize


class IssuedForecastTests(unittest.TestCase):
    def setUp(self):
        self.issue = pd.Timestamp("2026-12-01", tz="UTC")
        self.hours = pd.date_range(self.issue + pd.Timedelta(hours=1), periods=24, freq="h")
        observed = {"us_aqi": 120, "temperature_2m": 20, "precipitation": 0.0,
                    "relative_humidity_2m": 60, "uv_index": 1, "wind_speed_10m": 3.0,
                    "wind_direction_10m": 1}
        self.raw = pd.DataFrame([dict(observed, source_kind="archive", event_time=h.value // 10**6,
                                      available_at=(h + pd.Timedelta(days=10)).value // 10**6)
                                 for h in self.hours], index=self.hours)
        forecasts = [dict(observed, issue_time=self.issue.isoformat(), target_time=h.isoformat(),
                          horizon=i, wind_direction_10m=359, rain_probability=0.2)
                     for i, h in enumerate(self.hours, start=1)]
        self.state = {"mode": "experimental_live_model_estimates", "created_at": self.issue.isoformat(),
                      "forecasts": forecasts, "source_manifest": [
                          {"source": "weather", "retrieved_at": self.issue.isoformat(),
                           "wind_reference": {h.isoformat(): 2 for h in self.hours}}]}

    def test_alert_window_requires_all_hours_and_mature_references(self):
        as_of = self.hours[-1] + pd.Timedelta(days=10)
        evaluate = lambda when: matched_performance([self.state, self.state], self.raw, when)["sources"]["archive"]
        self.assertEqual(evaluate(as_of - pd.Timedelta(seconds=1))["complete_alert_windows"], 0)
        complete = evaluate(as_of)
        self.assertEqual(complete["complete_alert_windows"], 1)
        self.assertEqual(complete["alert_counts"]["us_aqi:high:101"], {"hit": 1})
        rain = next(s for s in complete["scores"] if s["metric"] == "rain_probability")
        self.assertAlmostEqual(rain["brier"], 0.04)

    def test_wind_wraparound_calm_hours_and_issue_time(self):
        self.raw.loc[self.hours[2], "wind_speed_10m"] = 0.1
        self.state["source_manifest"][0]["retrieved_at"] = self.hours[1].isoformat()
        result = summarize([self.state, self.state], self.raw)
        self.assertEqual(result["matched_pairs"], 21)
        first = result["by_horizon"][0]
        self.assertEqual((first["horizon"], first["model_angular_mae"], first["provider_angular_mae"]), (4, 2, 1))

    def test_rain_amount_scores_use_observed_wet_hours_and_keep_trace_separate(self):
        self.raw.loc[self.hours[:2], "precipitation"] = [0.1, 3.5]
        as_of = self.hours[-1] + pd.Timedelta(days=10)
        source = matched_performance([self.state], self.raw, as_of)["sources"]["archive"]
        scores = {r["lead"]: r for r in source["scores"] if r["metric"] == "precipitation"}
        self.assertEqual(scores[1]["wet"], {"n": 0, "mae": None, "rmse": None})
        self.assertEqual(scores[1]["dry_or_trace"]["n"], 1)
        self.assertAlmostEqual(scores[1]["dry_or_trace"]["mae"], 0.1)
        self.assertEqual(scores[2]["wet"], {"n": 1, "mae": 3.5, "rmse": 3.5})
        self.assertEqual(scores[2]["dry_or_trace"]["n"], 0)

    def test_rain_crossing_at_wrong_hour_is_a_false_alarm_and_a_miss(self):
        self.state["forecasts"][0]["precipitation"] = 12
        self.raw.loc[self.hours[1], "precipitation"] = 11
        as_of = self.hours[-1] + pd.Timedelta(days=10)
        report = matched_performance([self.state], self.raw, as_of)["sources"]["archive"]
        rule = "precipitation:high:10"
        self.assertEqual(report["alert_counts"][rule], {"hit": 1})
        hours = {r["lead"]: r for r in report["hourly_alert_counts"] if r["rule"] == rule}
        self.assertEqual(hours[1]["false_alarm"], 1)
        self.assertEqual(hours[2]["miss"], 1)

    def test_missing_rain_and_future_revision_do_not_distort_other_scores(self):
        self.raw.loc[self.hours[0], "precipitation"] = float("nan")
        as_of = self.hours[-1] + pd.Timedelta(days=10)
        revision = self.raw.iloc[[0]].assign(temperature_2m=99, available_at=as_of.value // 10**6 + 1)
        raw = pd.concat([self.raw, self.raw.iloc[[1]], revision])
        report = matched_performance([self.state], raw, as_of)["sources"]["archive"]
        scores = {(r["metric"], r["lead"]): r for r in report["scores"]}
        self.assertEqual(scores["temperature_2m", 1]["mae"], 0)
        self.assertNotIn(("rain_probability", 1), scores)
        self.assertEqual(scores["precipitation", 2]["n"], 1)
