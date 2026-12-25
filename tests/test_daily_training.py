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
