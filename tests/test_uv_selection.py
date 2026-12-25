import unittest

from agentweather.train import with_uv_fallback


class UVSelectionTests(unittest.TestCase):
    def test_only_strict_improvements_at_shorter_leads_use_the_daily_repeat(self):
        scores = []
        for horizon, ridge in [(1, 0.2), (2, 0.5), (3, 0.9), (24, 0.9)]:
            for family, rmse in [("ridge", ridge), ("seasonal_naive", 0.5)]:
                scores.append(dict(metric="uv_index", horizon=horizon, family=family, rmse=rmse))
        selected = {"family": "ridge", "loss": 0.9}
        amended = with_uv_fallback(selected, {"scores": scores})
        self.assertEqual(amended["daily_repeat_horizons"], {"3": 0.5})
        self.assertNotIn("daily_repeat_horizons", selected)
