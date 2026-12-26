import unittest
from unittest.mock import Mock, patch

from scripts.hopsworks_table_writer import retry_hdfs


class HopsworksWriterTests(unittest.TestCase):
    def test_transient_hdfs_failure_retries_the_same_operation(self):
        operation = Mock(side_effect=[OSError("Generic HdfsObjectStore error"), "verified"])
        with patch("scripts.hopsworks_table_writer.time.sleep") as sleep:
            self.assertEqual(retry_hdfs(operation), "verified")
            sleep.assert_called_once_with(3)
        self.assertEqual(operation.call_count, 2)

    def test_other_storage_errors_fail_immediately(self):
        operation = Mock(side_effect=PermissionError("permission denied"))
        with self.assertRaises(PermissionError):
            retry_hdfs(operation)
        operation.assert_called_once()
