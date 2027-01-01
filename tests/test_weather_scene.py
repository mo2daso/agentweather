import unittest
import pandas as pd
from agentweather.weather_scene import issue_conditions, weather_scene


class WeatherSceneTests(unittest.TestCase):
    def test_scene_uses_issue_hour_and_skips_reused_captures(self):
        hour = pd.Timestamp("2027-01-01T12:00Z")
        payload = {"hourly":{"time":["2027-01-01T12:00","2027-01-01T13:00"], "weather_code":[61,0],
                             "temperature_2m":[9,12], "is_day":[1,0]}}
        source = {"source":"weather", "conditions":issue_conditions(payload,hour)}
        state = {"source_manifest":[source]}
        scene = weather_scene(state)
        self.assertIn("Rain or drizzle · Cold",scene)
        self.assertIn("17:00",scene)
        self.assertNotIn("Clear sky",scene)
        source["reused_capture"] = True
        self.assertEqual("",weather_scene(state))
        self.assertIsNone(issue_conditions(payload,hour+pd.Timedelta(days=1)))
