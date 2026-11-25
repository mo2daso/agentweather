"""Repack background tables without altering fitted estimators or original artifacts."""
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def reference_frame(saved):
    value = saved["reference_features"]
    if isinstance(value, pd.DataFrame):
        return value
    return pd.DataFrame(value, columns=saved.get("reference_feature_columns", saved["feature_columns"]))


def portable_copy(source, destination):
    source, destination = Path(source), Path(destination)
    saved = joblib.load(source)
    reference = reference_frame(saved)
    # Reference timestamps are not inputs to drift/SHAP or model inference.
    saved["reference_features"] = reference.to_numpy(dtype=float)
    saved["reference_feature_columns"] = list(reference.columns)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(saved, destination)
    restored = joblib.load(destination)
    np.testing.assert_array_equal(restored["reference_features"], reference.to_numpy(dtype=float))
    before = saved["ridge"]["model"].predict(saved["ridge"]["scaler"].transform(reference.iloc[:3]))
    after = restored["ridge"]["model"].predict(restored["ridge"]["scaler"].transform(reference.iloc[:3]))
    np.testing.assert_allclose(before, after, atol=1e-10)
    return {"original_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "portable_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
            "change": "Reference table encoded as numeric array and names; fitted estimators and original file unchanged"}
