import unittest

import numpy as np

from agentweather.promotion import evaluate, improves, selected_values


class PromotionTests(unittest.TestCase):
    def test_pairwise_gate_rejects_ties_noise_and_last_hour_regression(self):
        incumbent = {"rmse": 10., "mae": 8., "rmse_24h": 12.}
        baseline = {"rmse": 11.}
        better = {"rmse": 9., "mae": 7.8, "rmse_24h": 11.5}
        self.assertTrue(improves(better, incumbent, baseline))
        for challenger in [incumbent, {**better, "rmse": 9.95}, {**better, "mae": 8.1},
                           {**better, "rmse_24h": 12.1}]:
            self.assertFalse(improves(challenger, incumbent, baseline))
        self.assertFalse(improves(better, incumbent, {"rmse": 8.9}))

    def test_live_blend_and_horizon_overrides_enter_comparison(self):
        predictions = {"ridge": np.full((2, 24, 8), 80.),
                       "seasonal_naive": np.full((2, 24, 8), 60.)}
        values = selected_values({"family": "ridge", "daily_repeat_weight": .3}, predictions, 3)
        np.testing.assert_allclose(values, 74.)
        protected = selected_values({"family": "ridge", "daily_repeat_weight": .5, "daily_repeat_until": 23}, predictions, 1)
        np.testing.assert_allclose(protected[:, :-1], 70.)
        np.testing.assert_allclose(protected[:, -1], 80.)
        values = selected_values({"family": "ridge", "daily_repeat_horizons": {"3": 1.}}, predictions, 4)
        self.assertEqual(values[0, 2], 60.)
        self.assertEqual(values[0, 3], 80.)

    def test_wind_gate_uses_short_compass_distance_and_excludes_calm_hours(self):
        actual = np.array([[1., 180., 90.]])
        forecast = np.array([[359., 0., 92.]])
        metrics = evaluate("wind_direction_10m", forecast, actual, np.array([[1., .1, 1.]]))
        self.assertEqual(metrics, {"rmse": 2., "mae": 2., "rmse_24h": 2.})

    def test_registry_changes_only_outputs_winning_both_periods(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import pandas as pd
        from agentweather.common import write_json
        from agentweather.data import METRICS
        from agentweather.promotion import select_live

        index = pd.date_range("2025-01-01", periods=24 * 181, freq="h", tz="UTC")
        actual = np.ones((len(index), 24, len(METRICS)), dtype=np.float32)
        earlier = np.zeros_like(actual)
        challenger = earlier.copy()
        challenger[:, :, 0] = 1.  # Beats the incumbent in both periods.
        challenger[:24 * 85, :, 1] = 1.  # Gains disappear in confirmation.
        baseline = np.full_like(actual, 5.)
        baseline[:, :, 3] = 10.
        families = ["ridge", "lstm", "sarimax", "ridge_wind_flow", "ridge_wind_trajectory",
                    "ridge_rain_trees", "ridge_rain_logistic"]
        def outputs(values):
            return {**dict.fromkeys(families, values), "seasonal_naive": baseline}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_file = root / "models/registry/current.json"
            incumbent = {"family": "ridge", "artifact": "models/old", "validation_rmse": 1., "loss": 1.}
            write_json(registry_file, {"status": "live", "selections": {k: incumbent for k in METRICS}})
            write_json(root / "models/old/metadata.json", {"train_last_target": "2024-12-31T23:00:00Z"})
            with patch("agentweather.promotion.ROOT", root), patch("agentweather.promotion.artifact_path", return_value=root / "models/old"), patch("agentweather.promotion.joblib.load"), patch("agentweather.holdout.family_predictions_for", side_effect=[outputs(challenger), outputs(earlier)]):
                registry = select_live({"train_last_target": "2024-12-30T00:00Z", "input_sha256": "new"},
                                       root / "models/new", pd.DataFrame(1., index=index, columns=METRICS), None, None,
                                       np.arange(len(index)), actual, {"reference_targets": actual[:10]})
            self.assertEqual(registry["selections"]["us_aqi"]["artifact"], "models/new")
            for metric in METRICS[1:]:
                self.assertEqual(registry["selections"][metric], incumbent)
            self.assertEqual(json.loads(registry_file.read_text()), registry)

    def test_seasonal_rain_reference_uses_local_target_hour_and_only_changes_rain(self):
        import pandas as pd
        from agentweather.rain_climate import add_rain_climate, climate_predictions, fit_rain_climate
        grid = np.zeros((12, 24, 2))
        grid[0, 0] = [2., .25]
        reference = climate_predictions(grid, pd.DatetimeIndex(["2025-12-31T18:00:00Z"]))
        np.testing.assert_array_equal(reference[0, 0], [2., .25])
        blended = add_rain_climate(np.ones((1, 24, 8)), reference)
        np.testing.assert_allclose(blended[0, 0, [2, 7]], [1.5, .625])
        np.testing.assert_array_equal(blended[:, :, [0, 1, 3, 4, 5, 6]], 1.)
        training = pd.DataFrame({"precipitation": [0., 2.]}, index=pd.date_range("2023-01-01", periods=2, freq="h", tz="UTC"))
        fitted = fit_rain_climate(training)
        self.assertTrue(np.isfinite(fitted).all())
        np.testing.assert_allclose(fitted[5, 0], [1., .5])
