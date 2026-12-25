"""Transport/schema checks without credentials or any remote API call."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import numpy as np
import pandas as pd

from agentweather import cloud
from agentweather.models import fit_ridge
from agentweather.serialization import portable_copy, reference_frame


class CloudContractTests(unittest.TestCase):
    def test_model_download_retries_in_clean_directory_before_installing(self):
        with patch.object(cloud, "project") as project, patch.object(cloud, "verify_bundle") as verify, patch.object(cloud.shutil, "copytree") as install:
            model = Mock(version=3)
            project.return_value.get_model_registry.return_value.get_models.return_value = [model]
            model.download.side_effect = lambda local_path: local_path
            verify.side_effect = [ValueError("Incomplete download"), None]
            self.assertEqual(cloud.download_models(), 3)
            first, second = [call.args[0] for call in verify.call_args_list]
            self.assertNotEqual(first, second)
            install.assert_called_once_with(second, cloud.ROOT / "models", dirs_exist_ok=True)

    def test_missing_credentials_fail_explicitly(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "not configured"):
            cloud.project()

    def test_event_milliseconds_do_not_depend_on_datetime_storage_precision(self):
        for precision in ("ns", "us", "ms"):
            index = pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC").as_unit(precision)
            table = cloud.frame_table(pd.DataFrame({"x": [1., 2.]}, index=index), available_at="2026-01-01T00:00Z")
            self.assertEqual(table.iloc[0]["event_time"], int(pd.Timestamp("2025-01-01T00:00Z").value//1_000_000))
            self.assertEqual(table.iloc[1]["event_time"]-table.iloc[0]["event_time"], 3600000)
            self.assertEqual(len(set(table["record_id"])), 2)
            self.assertEqual(set(table["source_kind"]), {"ERA5_and_CAMS_archive"})

    @patch.object(cloud, "project")
    def test_archived_feature_store_labels_round_trip(self, project):
        from agentweather.data import encoded_observations, features_for, horizon_targets
        from agentweather.ledger import Ledger
        from scripts.prepare_forecasting import FIELDS
        index = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
        raw = pd.DataFrame({field: np.arange(len(index), dtype=float) for field in FIELDS}, index=index)
        features, _ = features_for(raw)
        tables = {}
        def capture(fs, name, table):
            tables["agentweather_" + name] = table
        with tempfile.TemporaryDirectory() as folder, patch.object(cloud, "upload_table", side_effect=capture):
            cloud.sync(Ledger(Path(folder)/"ledger.db"), raw, features)
        fs = project.return_value.get_feature_store.return_value
        from unittest.mock import Mock
        fs.get_feature_group.side_effect = lambda name, version: Mock(read=lambda: tables[name])
        _, _, labels = cloud.read_training_tables()
        np.testing.assert_array_equal(labels.to_numpy(), encoded_observations(raw).to_numpy())
        np.testing.assert_array_equal(labels.shift(-24).to_numpy(), horizon_targets(raw)[:, -1])
        self.assertTrue(labels.shift(-24).tail(24).isna().all(axis=None))

    def test_hourly_upload_only_publishes_the_requested_run_then_its_state(self):
        from agentweather.ledger import Ledger
        published = []
        with tempfile.TemporaryDirectory() as folder:
            ledger = Ledger(Path(folder)/"ledger.sqlite")
            for run in ("older", "latest"):
                ledger.log("decision", {"run_id": run, "agent": "Forecast"}, event_id=run+"-event")
                ledger.save(run, {"run_id": run, "created_at": "2026-12-01T00:00:00Z"})
            def capture(fs, name, table):
                if not table.empty:
                    published.append((name, table.record_id.tolist()))
            with patch.object(cloud, "upload_table", side_effect=capture):
                cloud.sync_ledger(None, ledger, run_id="latest")
        self.assertEqual(published, [("decisions", ["latest-event"]), ("agent_events", ["latest-event"]),
                                     ("states", ["latest"])])

    def test_source_revisions_do_not_overwrite_the_archive(self):
        frame = pd.DataFrame({"x": [1]}, index=pd.date_range("2025", periods=1, tz="UTC"))
        archive = cloud.frame_table(frame)
        live = cloud.frame_table(frame, source_kind="live")
        self.assertNotEqual(archive.record_id[0], live.record_id[0])

    @patch.object(cloud, "project")
    def test_dashboard_reads_complete_events_for_latest_live_issue(self, project):
        def state(key, day, mode):
            time = f"2026-11-{day:02d}T00:00:00Z"
            return json.dumps(dict(run_id=key, forecasts=[dict(issue_time=time)], created_at=time, mode=mode))
        live = "experimental_live_model_estimates"
        states = pd.DataFrame({"payload": [state("a", 1, live), state("b", 2, live), state("c", 3, "historical")]})
        events = pd.DataFrame({"event_time": range(212), "payload": [json.dumps({"run_id": "b"})]*211 + ["{}"]})
        groups = project.return_value.get_feature_store.return_value.get_feature_group
        groups.return_value.read.side_effect = [states, events]
        result = cloud.read_dashboard()
        self.assertEqual(result["state"]["run_id"], "b")
        self.assertEqual(len(result["events"]), 211)
        since = groups.return_value.read.call_args.kwargs["start_time"]
        self.assertEqual(since, pd.Timestamp("2026-11-02T00:00:00Z").value // 1_000_000)

    @patch.object(cloud, "project")
    def test_dashboard_copy_survives_late_retries(self, project):
        from copy import deepcopy
        payload = json.loads((cloud.ROOT/"dashboard_data/retrospective.json").read_text())
        state = payload["state"]
        state["mode"] = "experimental_live_model_estimates"
        files = project.return_value.get_dataset_api.return_value
        stored = {}
        files.exists.side_effect = lambda name: name == cloud.DASHBOARD_FOLDER or name in stored
        files.list.side_effect = lambda directory, offset, limit: list(stored)[offset:offset+limit]
        def upload(local, directory, overwrite):
            self.assertFalse(overwrite)
            self.assertNotIn(directory+"/"+Path(local).name, stored)
            stored[directory+"/"+Path(local).name] = Path(local).read_bytes()
        def download(remote, local_path):
            Path(local_path).write_bytes(stored[remote])
            return local_path
        files.upload.side_effect = upload
        files.download.side_effect = download
        cloud.publish_dashboard(payload)
        older = deepcopy(payload)
        older["state"]["created_at"] = (pd.Timestamp(state["created_at"])-pd.Timedelta(hours=1)).isoformat()
        cloud.publish_dashboard(older)
        cloud.publish_dashboard(payload)
        self.assertEqual(files.upload.call_count, 2)
        result = cloud.read_published_dashboard(files)
        self.assertEqual(result["state"]["created_at"], state["created_at"])
        self.assertEqual(result["state"]["forecasts"], state["forecasts"])
        self.assertEqual(result["events"], payload["events"])

    def test_portable_reference_repack_preserves_original_and_inference(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder)/"original.joblib", Path(folder)/"portable.joblib"
            x = pd.DataFrame({"x": np.arange(32), "cycle": np.sin(np.arange(32))}, index=pd.date_range("2025-01-01", periods=32, freq="h", tz="UTC"))
            y = np.ones((32, 24, 9))
            saved = {"ridge": fit_ridge(x, y), "reference_features": x, "feature_columns": list(x.columns)}
            joblib.dump(saved, source)
            before = source.read_bytes()
            transport = portable_copy(source, target)
            self.assertEqual(source.read_bytes(), before)
            self.assertNotEqual(transport["original_sha256"], transport["portable_sha256"])
            restored = joblib.load(target)
            np.testing.assert_array_equal(reference_frame(restored).to_numpy(), x.to_numpy())
            self.assertIsInstance(restored["reference_features"], np.ndarray)


if __name__ == "__main__":
    unittest.main()
