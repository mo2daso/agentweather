"""Exercise the dashboard from the committed historical snapshot, without cloud keys."""
from pathlib import Path
import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_historical_dashboard_tabs_and_warning_render(self):
        path = Path(__file__).resolve().parents[1]/"streamlit_app.py"
        # Preserve OS home/profile settings needed by Streamlit on Windows.
        with patch.dict(os.environ, {"HOPSWORKS_PROJECT": "", "HOPSWORKS_API_KEY": ""}):
            app = AppTest.from_file(str(path)).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.tabs), 6)
        self.assertTrue(any("Historical demonstration" in warning.value for warning in app.warning))


if __name__ == "__main__":
    unittest.main()
