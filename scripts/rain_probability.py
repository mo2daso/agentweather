"""Chronological rain-probability experiments and reusable saved inference.

Selection/calibration use only pre-2025 data. No shuffled folds or oversampling.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

try:
    import prepare_forecasting as prep
except ModuleNotFoundError:
    from scripts import prepare_forecasting as prep


# Fixed small candidate set, declared before the 2025 comparison.
CONFIGS = {
    "constant": {"kind": "constant"},
    "monthly_prior": {"kind": "monthly"},
    "original_logistic": {"kind": "logistic", "features": "full", "C": 1.0},
    "weather_logistic": {"kind": "logistic", "features": "weather", "C": 0.01},
    "weather_logistic_calibrated": {"kind": "logistic", "features": "weather", "C": 0.01, "calibrate": True},
    "weather_boosting": {"kind": "boosting", "features": "weather"},
    "weather_boosting_calibrated": {"kind": "boosting", "features": "weather", "calibrate": True},
    "weather_boosting_calibrated_blend": {"kind": "boosting", "features": "weather", "calibrate": True, "blend": 0.5},
}

# Post-result diagnostic ablations are excluded from candidate selection.
DIAGNOSTIC_CONFIGS = {
    "full_logistic_stronger_penalty": {"kind": "logistic", "features": "full", "C": .01},
    "weather_logistic_original_penalty": {"kind": "logistic", "features": "weather", "C": 1.0},
}


def validate_probabilities(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("Expected nonempty aligned one-dimensional labels and probabilities")
    if not np.isfinite(y).all() or not np.isfinite(p).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary and all values finite")
    if (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be in [0, 1]")
    return y, p


def threshold_metrics(y, p, threshold=0.5):
    y, p = validate_probabilities(y, p)
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    observed, predicted = y == 1, p >= threshold
    tp = int((observed & predicted).sum())
    fp = int((~observed & predicted).sum())
    fn = int((observed & ~predicted).sum())
    tn = int((~observed & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    # F2 emphasizes recall; this diagnostic is not a hazard policy.
    f2 = 5 * tp / (5 * tp + 4 * fn + fp) if 5 * tp + 4 * fn + fp else 0.0
    return {"threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f2": f2,
            "predicted_wet_fraction": float(predicted.mean())}


def probability_metrics(y, p, reference_brier=None):
    y, p = validate_probabilities(y, p)
    result = prep.regression_scores(y, p)
    brier = float(np.mean((p-y)**2))
    result.update(wet_hours=int(y.sum()), wet_fraction=float(y.mean()),
                  mean_probability=float(p.mean()), brier_score=brier,
                  log_loss=float(log_loss(y, np.column_stack([1-p, p]), labels=[0, 1])),
                  average_precision=float(average_precision_score(y, p)) if y.sum() else None,
                  roc_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None)
    if reference_brier is not None:
        result["brier_skill_vs_constant"] = 1-brier/reference_brier if reference_brier > 0 else None
    return result


def reliability_table(y, p):
    """Fixed bins retain their sample counts; empty bins are omitted."""
    y, p = validate_probabilities(y, p)
    edges = np.array([0, .025, .05, .1, .2, .4, .6, .8, 1.0])
    bins = np.minimum(np.searchsorted(edges, p, side="right") - 1, len(edges)-2)
    rows = []
    for group in range(len(edges)-1):
        mask = bins == group
        if mask.any():
            rows.append({"lower": float(edges[group]), "upper": float(edges[group+1]),
                         "n": int(mask.sum()), "mean_probability": float(p[mask].mean()),
                         "observed_wet_fraction": float(y[mask].mean())})
    return rows


def weather_features(features):
    """Select weather inputs and causal interactions from the shared base table."""
    fields = ("temperature_2m_", "relative_humidity_2m_", "precipitation_",
              "wind_speed_10m_", "wind_direction_sin_", "wind_direction_cos_")
    columns = [name for name in features if name.startswith(fields)]
    columns += ["target_hour_sin", "target_hour_cos", "target_month_sin", "target_month_cos"]
    result = features[columns].copy()
    for name in [col for col in result if col.startswith("precipitation_") and "change" not in col]:
        result[name] = np.log1p(result[name])
    result["humidity_temperature_interaction"] = features["relative_humidity_2m_now"] * features["temperature_2m_now"] / 100
    result["wind_from_east_component"] = features["wind_speed_10m_now"] * features["wind_direction_sin_now"]
    result["wind_from_north_component"] = features["wind_speed_10m_now"] * features["wind_direction_cos_now"]
    return result


def chronological_blocks(index, labels, fit_end, calibration_end, evaluation_end):
    """Purge all +24h labels crossing each issue-time boundary."""
    if not index.equals(labels.index):
        raise ValueError("Labels must align with feature timestamps")
    target_time = index + pd.Timedelta(hours=prep.HORIZON)
    ready = labels.notna().to_numpy()
    fit_end, calibration_end, evaluation_end = [pd.Timestamp(t, tz="UTC") for t in (fit_end, calibration_end, evaluation_end)]
    if not fit_end < calibration_end < evaluation_end:
        raise ValueError("Chronological block boundaries must increase")
    return {"fit": ready & (target_time < fit_end),
            "calibration": ready & (index >= fit_end) & (target_time < calibration_end),
            "evaluation": ready & (index >= calibration_end) & (target_time < evaluation_end)}


class RainProbabilityModel:
    """Saved sklearn-compatible predictor on the shared ordered feature table."""

    classes_ = np.array([0, 1])

    def __init__(self, config):
        self.config = dict(config)

    def _features(self, frame):
        return weather_features(frame) if self.config.get("features") == "weather" else frame

    def _check(self, frame):
        if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None or frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
            raise ValueError("Rain inputs need unique increasing timezone-aware issue timestamps")
        if list(frame.columns) != self.feature_columns:
            raise ValueError("Rain feature schema/order differs from training")
        if not len(frame) or not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Rain inference requires nonempty complete finite features")

    def fit(self, features, labels, calibration_features, calibration_labels):
        if not features.index.equals(labels.index) or not calibration_features.index.equals(calibration_labels.index):
            raise ValueError("Rain inputs and labels must align")
        if features.empty or calibration_features.empty:
            raise ValueError("Both fit and calibration blocks must be present")
        if features.index.max() + pd.Timedelta(hours=prep.HORIZON) >= calibration_features.index.min():
            raise ValueError("Fit labels must precede the calibration issue-time block")
        if len(np.unique(labels)) != 2 or len(np.unique(calibration_labels)) != 2:
            raise ValueError("Fit and calibration blocks each require wet and dry labels")
        validate_probabilities(labels, np.full(len(labels), 0.5))
        validate_probabilities(calibration_labels, np.full(len(calibration_labels), 0.5))
        self.feature_columns = list(features.columns)
        self._check(features)
        self._check(calibration_features)
        self.frequency = float(labels.mean())
        # Monthly prior uses target months; shrink toward the global fit frequency.
        monthly = pd.DataFrame({"month": features["target_month"], "label": labels}).groupby("month")["label"].agg(["sum", "count"])
        self.monthly = {int(month): float((row["sum"] + 100*self.frequency)/(row["count"]+100)) for month, row in monthly.iterrows()}
        kind = self.config["kind"]
        self.estimator = None
        self.calibrator = None
        if kind == "logistic":
            estimator = make_pipeline(StandardScaler(), LogisticRegression(C=self.config["C"], max_iter=2000, solver="lbfgs"))
        elif kind == "boosting":
            estimator = HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=7,
                                                       min_samples_leaf=80, l2_regularization=10,
                                                       early_stopping=False, random_state=42)
        elif kind not in ("constant", "monthly"):
            raise ValueError("Unknown rain estimator")
        with warnings.catch_warnings(), threadpool_limits(limits=1):
            warnings.simplefilter("error", ConvergenceWarning)
            if kind in ("logistic", "boosting"):
                self.estimator = estimator.fit(self._features(features), labels.astype(int))
            if self.config.get("calibrate"):
                p = self._raw_probability(calibration_features)
                self.calibrator = LogisticRegression(C=1.0, max_iter=2000).fit(self._logits(p), calibration_labels.astype(int))
        return self

    @staticmethod
    def _logits(p):
        p = np.clip(np.asarray(p), 1e-6, 1-1e-6)
        return np.log(p/(1-p)).reshape(-1, 1)

    def _raw_probability(self, features):
        if self.config["kind"] == "constant":
            return np.full(len(features), self.frequency)
        if self.config["kind"] == "monthly":
            return features["target_month"].map(self.monthly).fillna(self.frequency).to_numpy()
        return self.estimator.predict_proba(self._features(features))[:, 1]

    def predict_proba(self, features):
        self._check(features)
        with threadpool_limits(limits=1):
            p = self._raw_probability(features)
            if self.calibrator is not None:
                p = self.calibrator.predict_proba(self._logits(p))[:, 1]
        blend = self.config.get("blend", 1.0)
        monthly = features["target_month"].map(self.monthly).fillna(self.frequency).to_numpy()
        p = blend*p + (1-blend)*monthly
        validate_probabilities(np.zeros(len(p)), p)
        return np.column_stack([1-p, p])


def select_threshold(y, p):
    """Choose a diagnostic F2 cutoff using pre-2025 out-of-fold predictions."""
    rows = [threshold_metrics(y, p, cutoff) for cutoff in (.025, .05, .075, .1, .15, .2, .3, .4, .5)]
    return max(rows, key=lambda row: (row["f2"], row["threshold"]))


def select_candidate(rows):
    """Mean held-out Brier score is the sole candidate-selection objective."""
    totals = {}
    for row in rows:
        current = totals.setdefault(row["candidate"], [0.0, 0])
        current[0] += row["brier_score"] * row["n"]
        current[1] += row["n"]
    if not totals:
        raise ValueError("No candidate evaluation results")
    scores = {name: total/n for name, (total, n) in totals.items()}
    return min(scores, key=lambda name: (scores[name], name)), scores
