"""Check leakage, forecast horizons, missing data, and circular errors."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_forecasting as prep


def source(periods=260):
    index = pd.date_range("2024-12-23", periods=periods, freq="h", tz="UTC")
    frame = pd.DataFrame({field: np.full(periods, 1.0) for field in prep.FIELDS})
    frame["temperature_2m"] = np.arange(periods, dtype=float)
    frame["timestamp_utc"] = index
    frame["city"] = "Faisalabad"
    return frame


class ForecastPreparationTests(unittest.TestCase):
    def test_future_changes_cannot_change_past_features(self):
        observations = prep.normalize(source())
        original = observations.copy(deep=True)
        before = prep.make_features(observations)
        changed = observations.copy(deep=True)
        changed.iloc[201:] = 999.0
        after = prep.make_features(changed)
        pd.testing.assert_frame_equal(before.iloc[:201], after.iloc[:201])
        pd.testing.assert_frame_equal(observations, original)
        self.assertEqual(before.iloc[200]["temperature_2m_mean_3h"], 199.0)
        self.assertEqual(before.iloc[200]["temperature_2m_lag_24h"], 176.0)

    def test_target_points_24_hours_ahead_and_tail_stays_unknown(self):
        observations = prep.normalize(source())
        targets = prep.make_targets(observations)
        self.assertEqual(targets.iloc[0]["target_temperature_2m"], 24.0)
        self.assertTrue(targets.iloc[-24:].isna().all().all())
        self.assertTrue(targets.iloc[:-24].notna().all().all())

    def test_rain_threshold_is_strict_and_missing_is_unknown(self):
        observations = prep.normalize(source())
        observations.loc[observations.index[24:28], "precipitation"] = [0, 0.1, 0.2, np.nan]
        result = prep.make_targets(observations)["target_rain_event"]
        self.assertEqual(result.iloc[:3].tolist(), [0, 0, 1])
        self.assertTrue(pd.isna(result.iloc[3]))

    def test_gap_is_not_compressed_or_imputed(self):
        raw = source().drop(index=180)
        observations = prep.normalize(raw)
        self.assertEqual(len(observations), 260)
        self.assertTrue(observations.iloc[180].isna().all())
        targets = prep.make_targets(observations)
        self.assertTrue(targets.iloc[156].isna().all())
        features = prep.make_features(observations)
        self.assertTrue(pd.isna(features.iloc[181]["temperature_2m_mean_3h"]))
        self.assertTrue(pd.isna(features.iloc[204]["temperature_2m_lag_24h"]))

    def test_training_labels_do_not_cross_validation_boundary(self):
        observations = prep.normalize(source())
        features, targets = prep.make_features(observations), prep.make_targets(observations)
        masks = prep.partition(features, targets)
        train_times = features.index[masks["train"]]
        self.assertGreater(len(train_times), 0)
        self.assertTrue(((train_times + pd.Timedelta(hours=24)) < prep.VALIDATION_START).all())
        self.assertEqual(int(masks["purged"].sum()), 24)
        self.assertEqual(int(masks["forecast_only"].sum()), 24)
        self.assertFalse((masks["train"] & masks["validation"]).any())
        self.assertFalse((masks["forecast_only"] & masks["train"]).any())

    def test_circular_north_and_error_wrap(self):
        observations = prep.normalize(source())
        observations.iloc[200, observations.columns.get_loc("wind_direction_10m")] = 360
        features = prep.make_features(observations)
        self.assertAlmostEqual(features.iloc[200]["wind_direction_sin_now"], 0)
        self.assertAlmostEqual(features.iloc[200]["wind_direction_cos_now"], 1)
        self.assertEqual(prep.angular_errors([359, 1, 90], [1, 359, 270]).tolist(), [2, 2, 180])

    def test_duplicate_unordered_and_impossible_values_fail(self):
        for kind in ("duplicate", "unordered", "bad_humidity", "infinity", "missing_time"):
            raw = source()
            if kind == "duplicate":
                raw.loc[1, "timestamp_utc"] = raw.loc[0, "timestamp_utc"]
            elif kind == "unordered":
                raw = raw.iloc[::-1]
            elif kind == "bad_humidity":
                raw.loc[0, "relative_humidity_2m"] = 101
            elif kind == "missing_time":
                raw.loc[0, "timestamp_utc"] = pd.NaT
            else:
                raw.loc[0, "temperature_2m"] = np.inf
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                prep.normalize(raw)

    def test_baseline_uses_issue_hour_and_train_only_rain_frequency(self):
        observations = prep.normalize(source())
        features, targets = prep.make_features(observations), prep.make_targets(observations)
        masks = prep.partition(features, targets)
        rows = prep.evaluate_baselines(observations, targets, masks)
        temperature = next(row for row in rows if row["output"] == "temperature_2m")
        self.assertEqual(temperature["mae"], 24)
        frequency = rows[-1]["training_probability"]
        changed = targets.copy(deep=True)
        changed.loc[masks["validation"], "target_rain_event"] = 0
        rerun = prep.evaluate_baselines(observations, changed, masks)
        self.assertEqual(rerun[-1]["training_probability"], frequency)
        self.assertEqual(prep.probability_scores([0, 1], [0.25, 0.75])["brier_score"], 0.0625)


if __name__ == "__main__":
    unittest.main()
