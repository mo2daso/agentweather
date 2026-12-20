import unittest

import numpy as np
from agentweather.wind import AngularRidge


class AngularRidgeTests(unittest.TestCase):
    def test_directions_on_either_side_of_north(self):
        x = np.zeros((20, 2))
        model = AngularRidge().fit(x, np.tile([358., 2.], 10))
        result = model.predict(x[:1])[0]
        self.assertLessEqual(abs((result+180)%360-180), 1)

    def test_opposed_directions_minimize_wrapped_squared_loss(self):
        x = np.ones((20, 1))
        prediction = AngularRidge().fit(x, np.tile([0., 180.], 10)).predict(x[:1])[0]
        self.assertIn(prediction, (90, 270))

class FlowFeaturesTests(unittest.TestCase):
    def test_rolling_velocity_uses_only_available_hours(self):
        import pandas as pd
        from agentweather.wind import flow_features
        index = pd.date_range("2025-01-01", periods=100, freq="h", tz="UTC")
        data = pd.DataFrame({"wind_speed_10m_now": 2., "wind_direction_sin_now": 1.,
                             "wind_direction_cos_now": 0., "issue_month_sin": 0.,
                             "issue_month_cos": 1.}, index=index)
        original = flow_features(data)
        data.loc[index[80]:, "wind_speed_10m_now"] = 10.
        updated = flow_features(data)
        pd.testing.assert_frame_equal(original.iloc[:80], updated.iloc[:80])
        self.assertTrue(np.isnan(original["flow_sin_72h"].iloc[70]))
        self.assertEqual(original["flow_sin_72h"].iloc[71], 2.)
