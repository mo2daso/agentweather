import unittest
from datetime import datetime, timedelta, timezone
from scripts.daily_training import backup_due


class DailyRecoveryTests(unittest.TestCase):
    def test_grace_period_active_runs_and_retry_cooldown(self):
        now = datetime(2026, 12, 26, 1, 17, tzinfo=timezone.utc)
        self.assertFalse(backup_due(now - timedelta(minutes=1), []))
        self.assertTrue(backup_due(now, []))
        self.assertFalse(backup_due(now, [{"status": "queued"}]))
        failed = {"status": "completed", "display_title": "Recover daily Faisalabad training", "created_at": now.isoformat()}
        self.assertFalse(backup_due(now + timedelta(hours=5), [failed]))
        self.assertTrue(backup_due(now + timedelta(hours=6), [failed]))

    def test_sync_recovery_respects_an_existing_daily_attempt(self):
        import os
        from unittest.mock import patch
        from scripts import daily_training
        now = datetime(2026, 12, 27, 5, tzinfo=timezone.utc)
        with patch.object(daily_training, "datetime") as clock, patch("sys.argv",["daily","sync-backup"]), patch.dict(os.environ,GITHUB_REPOSITORY="mo2daso/agentweather"), patch.object(daily_training,"api") as api, patch.object(daily_training.subprocess,"run") as dispatch:
            clock.now.return_value = now
            api.return_value = {"workflow_runs":[{"conclusion":"failure"}]}
            daily_training.main()
            dispatch.assert_not_called()
            api.return_value = {"workflow_runs":[]}
            daily_training.main()
            dispatch.assert_called_once()

    def test_sync_preflight_requires_a_completed_writeback(self):
        import os
        from unittest.mock import patch
        from scripts import daily_training
        now = datetime(2027, 1, 1, 10, tzinfo=timezone.utc)
        for conclusion in ("skipped", "success"):
            with self.subTest(conclusion=conclusion), patch.dict(os.environ, GITHUB_REPOSITORY="owner/repo"), patch.object(daily_training, "api") as api:
                api.side_effect = [{"workflow_runs":[{"id":42}]}, {"jobs":[{"name":"sync", "conclusion":conclusion}]}]
                self.assertEqual(daily_training.synced_today(now), conclusion == "success")
