"""Exercise the dashboard from the committed historical snapshot, without cloud keys."""
from pathlib import Path
import os
import json
import tempfile
import unittest
import pandas as pd
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


# A cold Streamlit/Altair import can exceed one minute on the local training machine.
APP_START_TIMEOUT = 180


class DashboardTests(unittest.TestCase):
    def test_current_and_expired_forecasts_have_distinct_notices(self):
        path = Path(__file__).resolve().parents[1]/"streamlit_app.py"
        original = json.loads((path.parent/"dashboard_data/retrospective.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder)/"snapshot.json"
            for hours_old in (0, 1, 3):
                issue = pd.Timestamp.now(tz="UTC").floor("h")-pd.Timedelta(hours=hours_old)
                state = original["state"]
                state["mode"] = "experimental_live_model_estimates"
                state["cloud_status"] = "published_from_feature_store"
                state["created_at"] = issue.isoformat()
                for h, row in enumerate(state["forecasts"], 1):
                    row.update(issue_time=issue.isoformat(), target_time=(issue+pd.Timedelta(hours=h)).isoformat())
                fixture.write_text(json.dumps(original), encoding="utf-8")
                with patch.dict(os.environ, {"HOPSWORKS_PROJECT": "", "HOPSWORKS_API_KEY": "", "AGENTWEATHER_SNAPSHOT": str(fixture)}):
                    app = AppTest.from_file(str(path)).run(timeout=APP_START_TIMEOUT)
                self.assertEqual(len(app.exception), 0)
                notices = app.info if hours_old < 2 else app.warning
                expected = {0: "Current-data model forecast", 1: "previous hourly issue", 3: "Update overdue"}[hours_old]
                self.assertTrue(any(expected in item.value for item in notices))

    def test_hosted_checkpoint_renders_with_hopsworks_offline(self):
        path = Path(__file__).resolve().parents[1] / "streamlit_app.py"
        fixture = json.loads((path.parent / "dashboard_data/retrospective.json").read_text())
        issue = pd.Timestamp.now(tz="UTC").floor("h")
        fixture["state"].update(mode="experimental_live_model_estimates", cloud_status="continuity_checkpoint")
        for lead, row in enumerate(fixture["state"]["forecasts"], 1):
            row.update(issue_time=issue.isoformat(), target_time=(issue + pd.Timedelta(hours=lead)).isoformat())
        environment = {"HOPSWORKS_PROJECT":"", "HOPSWORKS_API_KEY":"", "AGENTWEATHER_PUBLIC_FEED":"true", "AGENTWEATHER_SNAPSHOT":""}
        with patch.dict(os.environ, environment), patch("agentweather.forecast_feed.read_feed", return_value=fixture), patch("agentweather.cloud.project") as cloud:
            app = AppTest.from_file(str(path)).run(timeout=APP_START_TIMEOUT)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.metric), 4)
        self.assertTrue(any("published by GitHub Actions" in m.value for m in app.markdown))
        cloud.assert_not_called()

    def test_historical_dashboard_tabs_and_warning_render(self):
        path = Path(__file__).resolve().parents[1]/"streamlit_app.py"
        # Preserve OS home/profile settings needed by Streamlit on Windows.
        with patch.dict(os.environ, {"HOPSWORKS_PROJECT": "", "HOPSWORKS_API_KEY": "", "AGENTWEATHER_SNAPSHOT": str(path.parent/"dashboard_data/retrospective.json")}):
            app = AppTest.from_file(str(path)).run(timeout=APP_START_TIMEOUT)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.tabs), 6)
            self.assertEqual(len(app.metric), 4)
            lookup = app.selectbox(key="hour_lookup")
            self.assertEqual(len(lookup.options), 24)
            lookup.select_index(23).run(timeout=APP_START_TIMEOUT)
            self.assertEqual(len(app.table[0].value), 8)
            for group in ("Rain", "Wind"):
                app.radio[0].set_value(group).run(timeout=APP_START_TIMEOUT)
                self.assertEqual(len(app.exception), 0)
            self.assertTrue(any("clockwise from north" in item.value for item in app.caption))
            self.assertTrue(any("Historical demonstration" in warning.value for warning in app.warning))


if __name__ == "__main__":
    unittest.main()
