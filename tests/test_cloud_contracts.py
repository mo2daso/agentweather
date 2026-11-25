"""Transport/schema checks without credentials or any remote API call."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

from agentweather import cloud
from agentweather.models import fit_ridge
from agentweather.serialization import portable_copy, reference_frame


class CloudContractTests(unittest.TestCase):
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
