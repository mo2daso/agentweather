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
        values = selected_values({"family": "ridge", "daily_repeat_horizons": {"3": 1.}}, predictions, 4)
        self.assertEqual(values[0, 2], 60.)
        self.assertEqual(values[0, 3], 80.)

    def test_wind_gate_uses_short_compass_distance_and_excludes_calm_hours(self):
        actual = np.array([[1., 180., 90.]])
        forecast = np.array([[359., 0., 92.]])
        metrics = evaluate("wind_direction_10m", forecast, actual, np.array([[1., .1, 1.]]))
        self.assertEqual(metrics, {"rmse": 2., "mae": 2., "rmse_24h": 2.})
