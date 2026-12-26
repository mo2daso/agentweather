"""Pooled gradient-boosted hourly forecasts with issue-time features and target-hour cycles."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from .data import decode


def design(frame, rows, leads):
    source = frame.to_numpy(dtype=np.float32)[rows]
    hours = frame.index.tz_convert("Asia/Karachi").hour.to_numpy()[rows] + leads
    angle = 2 * np.pi * hours / 24
    return np.column_stack((source, leads, np.sin(angle), np.cos(angle))).astype(np.float32)


class HourlyBoost:
    def fit(self, features, targets):
        self.columns = [c for c in features if c.endswith(("_now", "_mean_24h", "_change_1h", "_sin", "_cos"))]
        # Cover every lead without treating 24 nearly identical copies as independent examples.
        rng = np.random.default_rng(42)
        rows = np.repeat(np.arange(len(features)), 3)
        offsets = rng.integers(0, 8, size=(len(features), 3))
        leads = (offsets + np.array([1, 9, 17])).ravel()
        x = design(features[self.columns], rows, leads)
        y = targets[rows, leads - 1]
        self.models = []
        with threadpool_limits(limits=2):
            for col in range(y.shape[1]):
                weights = np.minimum(y[:, 5], 5) if col in (6, 7) else None
                model = HistGradientBoostingRegressor(max_iter=85, learning_rate=.08, max_leaf_nodes=23,
                    min_samples_leaf=80, l2_regularization=3, early_stopping=False, random_state=42)
                self.models.append(model.fit(x, y[:, col], sample_weight=weights))
        return self

    def predict(self, features):
        rows = np.repeat(np.arange(len(features)), 24)
        leads = np.tile(np.arange(1, 25), len(features))
        x = design(features[self.columns], rows, leads)
        with threadpool_limits(limits=2):
            values = np.column_stack([m.predict(x) for m in self.models])
        return decode(values.reshape(len(features), 24, 9))

def final_lead_models(registry):
    """Carry forward the deployed day-ahead UV and rain estimators when their input contract matches."""
    import joblib
    from .common import artifact_path

    result = {}
    for metric, base, field in (("uv_index", "ridge", "ridge"), ("rain_probability", "ridge_rain_trees", "rain_tree_24h")):
        selection = registry["selections"][metric]
        if "24" in selection.get("daily_repeat_horizons", {}) or (selection.get("daily_repeat_weight") and selection.get("daily_repeat_until", 24) >= 24):
            continue
        bundle = joblib.load(artifact_path(selection["artifact"]) / "models.joblib")
        if selection["family"] == base:
            result[metric] = {"estimator": bundle[field], "artifact": selection["artifact"], "family": base}
        elif selection["family"] == "boost_preserve_" + metric:
            result[metric] = bundle["final_lead_models"][metric]
    return result


def with_final_lead(values, x, metric, saved):
    from .models import ridge_predict

    result = values.copy()
    estimator = saved["final_lead_models"][metric]["estimator"]
    if metric == "uv_index":
        result[:, -1, 4] = ridge_predict(estimator, x)[:, -1, 4]
    elif metric == "rain_probability":
        result[:, -1, 7] = estimator.predict(x)
    else:
        raise ValueError("No final-lead estimator for " + metric)
    return result
