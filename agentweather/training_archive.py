"""Extend the training archive using completed ERA5 and CAMS days."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from scripts import prepare_forecasting as prep
from scripts.collect_sample import SOURCES, collect
from .cloud import frame_table, project, read_training_tables, write_tables
from .common import load_environment
from .data import encoded_observations, features_for
from .ingest import align_payload


def archive_chunk(folder):
    parts = []
    for name, source in SOURCES.items():
        payload = json.loads((folder / name / "response.json").read_text(encoding="utf-8"))
        parts.append(align_payload(payload, source["variables"]))
    return parts[0].join(parts[1], how="outer")[prep.FIELDS]


def extend_archive(tables, extra, cloud_only=False):
    raw, features, labels = tables
    cutoff = min(table.index.max() for table in tables)
    extra = extra.loc[extra.index > cutoff].sort_index().astype(float)
    if extra.empty:
        return
    expected = pd.date_range(cutoff + pd.Timedelta(hours=1), extra.index[-1], freq="h")
    if not extra.index.as_unit("ns").equals(expected.as_unit("ns")) or extra.isna().any(axis=None):
        raise ValueError("Archive extension has missing or duplicate hours or missing measurements")
    if os.getenv("CONTINUITY_DIR") and not cloud_only:
        from .continuity import store
        path = store() / "archive.parquet"
        extra["available_at"] = pd.Timestamp.now(tz="UTC").value // 1_000_000
        pd.concat([pd.read_parquet(path), extra]).to_parquet(path)
        return
    combined = pd.concat([raw.loc[:cutoff].tail(300), extra])
    prepared, _ = features_for(combined)
    fs = project().get_feature_store()
    tables = [("raw", extra), ("labels", encoded_observations(extra)), ("features", prepared.loc[extra.index])]
    write_tables(fs, [(name, frame_table(table)) for name, table in tables])
    print(f"Stored {len(extra)} new archive hours through {extra.index[-1]}", flush=True)


def refresh():
    if os.getenv("CONTINUITY_DIR"):
        from .continuity import training_tables
        tables = training_tables()
    else:
        tables = read_training_tables()
    start = min(table.index.max() for table in tables) + pd.Timedelta(hours=1)
    end = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=10)
    chunks = []
    with TemporaryDirectory() as temporary:
        while start <= end:
            last = min(start + pd.Timedelta(days=30), end)
            for name in SOURCES:
                collect(name, start.date(), last.date(), Path(temporary), verbose=False)
            chunks.append(archive_chunk(Path(temporary) / f"{start.date()}_{last.date()}"))
            start = last + pd.Timedelta(days=1)
    if chunks:
        extend_archive(tables, pd.concat(chunks))


if __name__ == "__main__":
    load_environment()
    refresh()

