import unittest
from datetime import datetime, timezone
from unittest.mock import Mock

from scripts.hopsworks_hourly_backup import VERIFY_STEP, check_hour


class HourlyBackupTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.token = Mock(return_value="test-token")
        self.now = datetime(2026, 12, 25, 16, 35, tzinfo=timezone.utc)

    def check(self, runs, steps=()):
        listing, jobs = Mock(), Mock()
        listing.json.return_value = {"workflow_runs": runs}
        jobs.json.return_value = {"jobs": [{"steps": steps}]}
        self.client.get.side_effect = [listing, jobs]
        return check_hour(self.client, self.now, self.token)

    def test_active_forecast(self):
        self.check([{"status": "in_progress", "id": 10}])
        self.token.assert_not_called()
        self.client.post.assert_not_called()

    def test_verified_forecast(self):
        self.check([{"status": "completed", "id": 10, "conclusion": "success", "jobs_url": "jobs"}],
                   [{"name": VERIFY_STEP, "conclusion": "success"}])
        self.token.assert_not_called()
        self.client.post.assert_not_called()

    def test_successful_workflow_without_verified_feed_needs_forecast(self):
        self.check([{"status": "completed", "id": 10, "conclusion": "success", "jobs_url": "jobs"}])
        self.client.post.assert_called_once()

    def test_missing_forecast_dispatches_on_main(self):
        self.check([])
        self.assertEqual(self.client.post.call_args.kwargs["json"],
                         {"ref": "main", "inputs": {"trigger_source": "hopsworks_timer"}})
        self.assertEqual(self.client.get.call_args.kwargs["params"]["created"], ">=2026-12-25T16:00:00Z")
