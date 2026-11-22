"""Check training-only scaling, saved inference, and feature safety."""

import io
from pathlib import Path
import sys
import unittest

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_forecasting as prep
import train_classical as classical


class ClassicalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        index = pd.date_range("2024-01-01", periods=80, freq="h", tz="UTC")
        x = np.arange(80, dtype=float)
        cls.features = pd.DataFrame({"trend": x, "cycle": np.sin(x)}, index=index)
        cls.targets = pd.DataFrame({f"target_{field}": 1 + x / 100 for field in prep.OUTPUTS}, index=index)
        cls.targets["target_rain_event"] = (x % 3 == 0).astype(float)
        cls.observations = pd.DataFrame({"wind_direction_10m": np.full(80, 359.0)}, index=index)
        cls.models = classical.fit_models(cls.features.iloc[:60], cls.targets.iloc[:60])

    def test_scalers_fit_training_only(self):
        expected = self.features.iloc[:60].mean().to_numpy()
        for name in ("regression", "rain"):
            np.testing.assert_allclose(self.models[name].named_steps["standardscaler"].mean_, expected)
        self.assertNotEqual(expected[0], self.features.mean().iloc[0])

    def test_saved_model_reproduces_finite_bounded_predictions(self):
        features, observations = self.features.iloc[60:], self.observations.iloc[60:]
        before = classical.predict(self.models, features, observations)
        buffer = io.BytesIO()
        joblib.dump(self.models, buffer)
        buffer.seek(0)
        after = classical.predict(joblib.load(buffer), features, observations)
        pd.testing.assert_frame_equal(before, after)
        self.assertTrue(np.isfinite(after.to_numpy()).all())
        self.assertTrue(after["rain_event"].between(0, 1).all())
        self.assertTrue(after["wind_direction_10m"].between(0, 360, inclusive="left").all())
        self.assertTrue(after["relative_humidity_2m"].between(0, 100).all())

    def test_prediction_rejects_schema_changes_and_missing_features(self):
        for kind in ("reordered", "missing"):
            changed = self.features.copy()
            if kind == "reordered":
                changed = changed[changed.columns[::-1]]
            else:
                changed.iloc[0, 0] = np.nan
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                classical.predict(self.models, changed, self.observations)

    def test_single_class_rain_is_reported(self):
        changed = self.targets.copy()
        changed["target_rain_event"] = 0.0
        with self.assertRaisesRegex(ValueError, "both wet and dry"):
            classical.fit_models(self.features, changed)


if __name__ == "__main__":
    unittest.main()
