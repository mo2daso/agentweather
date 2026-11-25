"""Save SHAP explanations for the Ridge candidate, not unexplained selected models."""
import json
import joblib
import numpy as np
import os
from .common import ROOT
os.environ.setdefault("MPLCONFIGDIR", str(ROOT/"tmp/matplotlib"))
import shap

from .common import write_json, artifact_path
from .data import load_history, features_for, METRICS
from .serialization import reference_frame


def main():
    registry = json.loads((ROOT / "models/registry/current.json").read_text())
    artifact = artifact_path(registry["selections"]["us_aqi"]["artifact"]) / "models.joblib"
    saved = joblib.load(artifact)
    ridge, scaler = saved["ridge"]["model"], saved["ridge"]["scaler"]
    reference = scaler.transform(reference_frame(saved))
    observations, fingerprint = load_history()
    features, _ = features_for(observations)
    x = scaler.transform(features.iloc[[-1]])
    values = shap.LinearExplainer(ridge, reference)(x)
    raw = ridge.predict(x)[0]
    rows = []
    for col, metric in enumerate(METRICS[:6]):
        output = 23*9+col
        contributions = values.values[0, :, output]
        baseline = float(values.base_values[0, output])
        np.testing.assert_allclose(baseline+contributions.sum(), raw[output], atol=1e-7)
        strongest = np.argsort(np.abs(contributions))[::-1][:12]
        rows.append({"metric": metric, "horizon": 24, "base_value": baseline, "raw_prediction": float(raw[output]),
                     "contributions": [{"feature": features.columns[index], "shap_value": float(contributions[index])} for index in strongest]})
    write_json(ROOT / "docs/explainability/ridge_shap.json", {"method": "SHAP LinearExplainer", "candidate": "Ridge",
               "input_sha256": fingerprint, "issue_time": observations.index[-1].isoformat(),
               "scope": "Pre-bound Ridge candidate outputs; not explanations of selected SARIMAX/LSTM/naive forecasts", "outputs": rows})
    print("Saved SHAP explanations and verified additivity for six continuous Ridge outputs")


if __name__ == "__main__":
    main()
