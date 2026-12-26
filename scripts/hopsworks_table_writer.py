"""Run inside the Hopsworks project to commit one staged batch of keyed tables."""
import hashlib
import json
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory

import pandas as pd


def retry_hdfs(operation):
    for attempt in range(4):
        try:
            return operation()
        except OSError as error:
            if "hdfsobjectstore" not in str(error).lower() or attempt == 3:
                raise
            time.sleep(3 * 2**attempt)


def main(stage):
    import hopsworks

    project = hopsworks.login()
    fs = project.get_feature_store()
    files = project.get_dataset_api()
    with TemporaryDirectory() as folder:
        def fetch(name):
            return Path(files.download(stage + "/" + name, local_path=str(Path(folder) / name)))
        for entry in json.loads(fetch("tables.json").read_text()):
            name = entry["name"]
            path = fetch(name + ".parquet")
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError("Invalid staged " + name)
            expected = pd.read_parquet(path)
            group = fs.get_or_create_feature_group(name="agentweather_" + name, version=1,
                                                    primary_key=["record_id"], event_time="event_time", online_enabled=False)
            retry_hdfs(lambda: group.insert(expected, write_options={"wait_for_job": True}))
            actual = retry_hdfs(lambda: group.read(start_time=int(expected.event_time.min()), end_time=int(expected.event_time.max()) + 1))
            actual = actual.loc[actual.record_id.isin(expected.record_id), expected.columns].copy()
            for column in ("event_time", "available_at"):
                if column in actual and pd.api.types.is_datetime64_any_dtype(actual[column]):
                    actual[column] = pd.to_datetime(actual[column], utc=True).astype("datetime64[ms, UTC]").astype("int64")
            def ordered(table):
                return table.sort_values("record_id").reset_index(drop=True)
            pd.testing.assert_frame_equal(ordered(expected), ordered(actual), check_dtype=False, check_exact=True)
            print("Verified", name, len(actual), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
