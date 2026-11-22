"""Rain probability safeguards and metrics, using synthetic observations."""

import io
from pathlib import Path
import sys
import unittest

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_forecasting as prep
import rain_probability as rain
import train_classical as classical


def examples():
    index = pd.date_range("2023-01-01", periods=800, freq="h", tz="UTC")
    rng = np.random.default_rng(42)
    raw = pd.DataFrame({field: np.ones(len(index), dtype=float) for field in prep.FIELDS})
    raw["temperature_2m"] = 20 + rng.normal(size=len(index))
    raw["relative_humidity_2m"] = 50 + rng.uniform(-10, 10, len(index))
    raw["precipitation"] = np.where(np.arange(len(index)) % 9 < 2, 0.2, 0)
    raw["city"], raw["timestamp_utc"] = "Faisalabad", index
    obs = prep.normalize(raw)
    features, targets = prep.make_features(obs), prep.make_targets(obs)
    mask = features.notna().all(axis=1) & targets.notna().all(axis=1)
    return obs, features.loc[mask], targets.loc[mask]


class RainMetricTests(unittest.TestCase):
    def test_probability_and_cutoff_metrics_are_distinct(self):
        y, p = [0, 0, 1, 1], [.01, .04, .1, .2]
        metrics = rain.probability_metrics(y, p)
        self.assertAlmostEqual(metrics["brier_score"], np.mean((np.asarray(y)-p)**2))
        self.assertEqual(rain.threshold_metrics(y, p, .5)["recall"], 0)
        self.assertEqual(rain.threshold_metrics(y, p, .1)["recall"], 1)
        self.assertEqual(metrics, rain.probability_metrics(y, p))

    def test_reliability_includes_zero_one_and_all_records(self):
        table = rain.reliability_table([0, 1, 0, 1], [0, 1, .05, .1])
        self.assertEqual(sum(row["n"] for row in table), 4)
        self.assertEqual(table[0]["mean_probability"], 0)
        self.assertEqual(table[-1]["mean_probability"], 1)

    def test_invalid_probabilities_and_labels_fail(self):
        for y, p in [([0], [1.1]), ([2], [.5]), ([0], [np.nan]), ([], []), ([0, 1], [.5])]:
            with self.subTest(y=y, p=p), self.assertRaises(ValueError):
                rain.probability_metrics(y, p)

    def test_no_wet_month_is_reported_without_fake_auc(self):
        metrics = rain.probability_metrics([0, 0], [.1, .2])
        self.assertIsNone(metrics["average_precision"])
        self.assertIsNone(metrics["roc_auc"])
        self.assertIsNone(rain.threshold_metrics([0, 0], [.1, .2])["recall"])

    def test_selection_is_weighted_by_evaluation_count(self):
        rows = [{"candidate": "a", "brier_score": .01, "n": 10},
                {"candidate": "a", "brier_score": .1, "n": 90},
                {"candidate": "b", "brier_score": .07, "n": 100}]
        selected, scores = rain.select_candidate(rows)
        self.assertEqual(selected, "b")
        self.assertAlmostEqual(scores["a"], .091)


class RainTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs, cls.features, cls.targets = examples()
        cls.labels = cls.targets["target_rain_event"]

    def fit_candidate(self, name):
        return rain.RainProbabilityModel(rain.CONFIGS[name]).fit(self.features.iloc[:180], self.labels.iloc[:180],
                                                               self.features.iloc[204:360], self.labels.iloc[204:360])

    def test_all_candidates_save_and_reload_valid_probabilities(self):
        evaluation = self.features.iloc[384:404]
        for name in rain.CONFIGS:
            with self.subTest(candidate=name):
                model = self.fit_candidate(name)
                before = model.predict_proba(evaluation)
                buffer = io.BytesIO()
                joblib.dump(model, buffer)
                buffer.seek(0)
                after = joblib.load(buffer).predict_proba(evaluation)
                np.testing.assert_allclose(before, after, atol=1e-12)
                self.assertTrue(np.isfinite(after).all())
                self.assertTrue(((after >= 0) & (after <= 1)).all())
                np.testing.assert_allclose(after.sum(axis=1), 1)

    def test_fit_and_calibration_cannot_share_horizon_labels(self):
        with self.assertRaisesRegex(ValueError, "precede"):
            rain.RainProbabilityModel(rain.CONFIGS["weather_logistic"]).fit(
                self.features.iloc[:180], self.labels.iloc[:180], self.features.iloc[180:360], self.labels.iloc[180:360])

    def test_chronological_blocks_purge_both_boundaries(self):
        features = self.features
        boundary1 = str(features.index[240].date())
        boundary2 = str(features.index[400].date())
        boundary3 = str((features.index[-1] + pd.Timedelta(days=1)).date())
        masks = rain.chronological_blocks(features.index, self.labels, boundary1, boundary2, boundary3)
        for name, boundary in [("fit", boundary1), ("calibration", boundary2)]:
            self.assertTrue(((features.index[masks[name]] + pd.Timedelta(hours=24)) < pd.Timestamp(boundary, tz="UTC")).all())
        self.assertFalse((masks["fit"] & masks["calibration"]).any())
        self.assertFalse((masks["calibration"] & masks["evaluation"]).any())

    def test_weather_transform_does_not_use_future_rows(self):
        before = rain.weather_features(self.features)
        changed = self.features.copy(deep=True)
        changed.iloc[200:] *= 2
        after = rain.weather_features(changed)
        pd.testing.assert_frame_equal(before.iloc[:200], after.iloc[:200])

    def test_rain_replacement_preserves_other_forecast_outputs(self):
        models = classical.fit_models(self.features.iloc[:180], self.targets.iloc[:180])
        evaluation = self.features.iloc[384:404]
        observations = self.obs.loc[evaluation.index]
        before = classical.predict(models, evaluation, observations)
        models["rain"] = self.fit_candidate("weather_logistic")
        after = classical.predict(models, evaluation, observations)
        pd.testing.assert_frame_equal(before.drop(columns="rain_event"), after.drop(columns="rain_event"))

    def test_schema_and_missing_data_rejected(self):
        model = self.fit_candidate("weather_logistic")
        changed = self.features.iloc[384:404].copy()
        with self.assertRaisesRegex(ValueError, "schema"):
            model.predict_proba(changed[changed.columns[::-1]])
        changed.iloc[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            model.predict_proba(changed)


if __name__ == "__main__":
    unittest.main()
