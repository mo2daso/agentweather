import unittest
from unittest.mock import Mock

import numpy as np

from agentweather.hourly_boost import with_final_lead
from agentweather.wind import blend_bearings


class TrajectoryTests(unittest.TestCase):
    def test_rain_change_is_confined_to_final_hour_and_metric(self):
        values = np.full((3, 24, 8), .2)
        estimator = Mock()
        estimator.predict.return_value = np.array([.05, .3, .1])
        output = with_final_lead(values, np.ones((3, 1)), "rain_probability",
                                 {"final_lead_models": {"rain_probability": {"estimator": estimator}}})
        expected = values.copy()
        expected[:, -1, 7] = estimator.predict.return_value
        np.testing.assert_array_equal(output, expected)
        self.assertTrue((values == .2).all())

    def test_wind_ensemble_wraps_at_north(self):
        np.testing.assert_allclose(blend_bearings(np.array([355., 20., 90.]), np.array([5., 200., 100.])), [0., 20., 95.])
