"""Investigate rain errors, select on pre-2025 folds, and report 2025 results."""

import hashlib
import json
import os
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn

import prepare_forecasting as prep
import train_classical as classical
from rain_probability import (CONFIGS, DIAGNOSTIC_CONFIGS, RainProbabilityModel, chronological_blocks,
                              probability_metrics, reliability_table, select_candidate,
                              select_threshold, threshold_metrics)

os.environ.setdefault("MPLCONFIGDIR", str(prep.ROOT / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

OUT = prep.ROOT / "docs/forecasting/rain"
FOLDS = [("2023-07-01", "2024-01-01", "2024-07-01"),
         ("2024-01-01", "2024-07-01", "2025-01-01")]


def block_manifest(features, labels, masks):
    result = {}
    for name, mask in masks.items():
        index = features.index[mask]
        if len(index) == 0:
            raise ValueError(f"Empty chronological block: {name}")
        result[name] = {"rows": len(index), "wet_hours": int(labels.loc[mask].sum()),
                        "first_issue": index[0].isoformat(), "last_issue": index[-1].isoformat(),
                        "last_target": (index[-1] + pd.Timedelta(hours=24)).isoformat()}
    return result


def plot_diagnostics(y, predictions, metrics, monthly):
    colors = {"original_logistic": "#a65034", "selected": "#176b87", "training_frequency": "#657262"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, p in predictions.items():
        table = reliability_table(y, p)
        axes[0].plot([row["mean_probability"] for row in table], [row["observed_wet_fraction"] for row in table],
                     marker="o", label=name.replace("_", " "), color=colors[name])
        if name == "selected":
            for row in table:
                if row["n"] < 20:
                    axes[0].annotate(f"n={row['n']}", (row["mean_probability"], row["observed_wet_fraction"]),
                                     xytext=(4, -14), textcoords="offset points", fontsize=8, color=colors[name])
        axes[1].hist(p, bins=np.linspace(0, 1, 26), histtype="step", linewidth=1.5, label=name.replace("_", " "), color=colors[name])
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    axes[0].set(xlabel="Mean forecast probability in bin", ylabel="Observed wet fraction", xlim=(0, 1), ylim=(0, 1), title="Reliability: are probabilities believable?")
    axes[1].set(xlabel="Forecast probability", ylabel="Hourly examples (log scale)", yscale="log", title="Most forecasts concern dry hours")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.15)
    fig.suptitle("Faisalabad +24h rain | 2025 development comparison", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "01_calibration.png", dpi=145)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, p in predictions.items():
        if name == "training_frequency":
            # A constant predictor has no ranking ability. Joining its endpoint
            # to precision=1 at recall=0 would imply nonexistent useful skill.
            continue
        precision, recall, _ = precision_recall_curve(y, p)
        ax.step(recall, precision, where="post", label=f"{name.replace('_', ' ')} (AP {metrics[name]['average_precision']:.3f})", color=colors[name])
    ax.axhline(float(y.mean()), linestyle="--", color=colors["training_frequency"], label=f"constant predictor / prevalence (AP {y.mean():.3f})")
    ax.set(xlabel="Recall: share of wet hours detected", ylabel="Precision: share of wet predictions that are correct", xlim=(0, 1), ylim=(0, 1), title="Rain detection across probability cutoffs")
    ax.legend(fontsize=8)
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(OUT / "02_precision_recall.png", dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for name in predictions:
        part = monthly[monthly["model"] == name]
        axes[0].plot(part["month"], part["brier_score"], marker="o", label=name.replace("_", " "), color=colors[name])
    observed = monthly[monthly["model"] == "selected"]
    axes[1].bar(observed["month"], observed["wet_hours"], color=colors["selected"])
    axes[0].set(ylabel="Brier score (lower is better)", title="Aggregate improvement can hide seasonal weaknesses")
    axes[0].legend(fontsize=8)
    axes[1].set(xlabel="Target month in Pakistan time", ylabel="Observed wet hours")
    axes[1].tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUT / "03_monthly_errors.png", dpi=145)
    plt.close(fig)


def main():
    fingerprint = hashlib.sha256(prep.DATA.read_bytes()).hexdigest()
    audit = json.loads((prep.ROOT / "docs/audit_2023_2025/summary.json").read_text())
    if fingerprint != audit["joined_dataset_sha256"]:
        raise ValueError("Dataset differs from audited history")
    observations = prep.normalize(pd.read_csv(prep.DATA))
    all_features, all_targets = prep.make_features(observations), prep.make_targets(observations)
    ready = all_features.notna().all(axis=1) & all_targets.notna().all(axis=1)
    features, targets = all_features.loc[ready], all_targets.loc[ready]
    labels = targets["target_rain_event"]
    experiments = {**CONFIGS, **DIAGNOSTIC_CONFIGS}
    rows, manifests, oof = [], [], {name: [] for name in experiments}
    for fold, boundaries in enumerate(FOLDS, start=1):
        masks = chronological_blocks(features.index, labels, *boundaries)
        manifests.append(block_manifest(features, labels, masks))
        for name, config in experiments.items():
            model = RainProbabilityModel(config).fit(features.loc[masks["fit"]], labels.loc[masks["fit"]],
                                                      features.loc[masks["calibration"]], labels.loc[masks["calibration"]])
            probability = model.predict_proba(features.loc[masks["evaluation"]])[:, 1]
            actual = labels.loc[masks["evaluation"]]
            scores = probability_metrics(actual, probability)
            rows.append({"fold": fold, "candidate": name, "selection_eligible": name in CONFIGS, **scores})
            oof[name].append(pd.DataFrame({"label": actual, "probability": probability}))
        print(f"Finished pre-2025 chronological fold {fold}", flush=True)
    selected, selection_scores = select_candidate([row for row in rows if row["selection_eligible"]])
    # Lock the choice and cutoff before calculating any 2025 candidate scores.
    selected_oof = pd.concat(oof[selected])
    diagnostic_threshold = select_threshold(selected_oof["label"], selected_oof["probability"])
    print(f"Selected {selected} using pre-2025 Brier only; diagnostic cutoff {diagnostic_threshold['threshold']}", flush=True)
    final_masks = chronological_blocks(features.index, labels, "2024-07-01", "2025-01-01", "2026-01-01")
    selected_model = RainProbabilityModel(CONFIGS[selected]).fit(features.loc[final_masks["fit"]], labels.loc[final_masks["fit"]],
                                                                 features.loc[final_masks["calibration"]], labels.loc[final_masks["calibration"]])
    main_masks = prep.partition(all_features, all_targets)
    # Rebuild the first model to make this script independent of local binaries.
    original = classical.fit_models(all_features.loc[main_masks["train"]], all_targets.loc[main_masks["train"]])
    evaluation_features = features.loc[final_masks["evaluation"]]
    evaluation_targets = targets.loc[final_masks["evaluation"]]
    if not evaluation_features.index.equals(all_features.index[main_masks["validation"]]):
        raise ValueError("Rain comparison must use exactly the original validation timestamps")
    evaluation_observations = observations.loc[evaluation_features.index]
    old_prediction = classical.predict(original, evaluation_features, evaluation_observations)
    improved = dict(original)
    improved["rain"] = selected_model
    prediction = classical.predict(improved, evaluation_features, evaluation_observations)
    pd.testing.assert_frame_equal(prediction.drop(columns="rain_event"), old_prediction.drop(columns="rain_event"))
    y = evaluation_targets["target_rain_event"]
    frequency = float(all_targets.loc[main_masks["train"], "target_rain_event"].mean())
    predictions = {"training_frequency": np.full(len(y), frequency),
                   "original_logistic": old_prediction["rain_event"].to_numpy(),
                   "selected": prediction["rain_event"].to_numpy()}
    reference = float(np.mean((predictions["training_frequency"]-y.to_numpy())**2))
    metrics = {name: probability_metrics(y, p, reference) for name, p in predictions.items()}
    cutoffs = {name: {"at_0_5": threshold_metrics(y, p),
                      "at_selected_diagnostic_cutoff": threshold_metrics(y, p, diagnostic_threshold["threshold"])} for name, p in predictions.items()}
    monthly_rows = []
    target_local = (y.index + pd.Timedelta(hours=24)).tz_convert("Asia/Karachi")
    month_keys = np.asarray(target_local.strftime("%Y-%m"))
    # UTC-bounded data contributes five hours to January 2026; keep that visible.
    for month in sorted(set(month_keys)):
        mask = month_keys == month
        for name, p in predictions.items():
            monthly_rows.append({"month": month, "model": name, **probability_metrics(y.loc[mask], p[mask])})
    monthly = pd.DataFrame(monthly_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    artifact_dir = prep.ROOT / "models/rain_improved_24h"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact = artifact_dir / "model.joblib"
    joblib.dump(improved, artifact)
    restored = classical.predict(joblib.load(artifact), evaluation_features, evaluation_observations)
    np.testing.assert_allclose(restored, prediction, rtol=1e-12, atol=1e-12)
    local = prep.ROOT / "data/forecasting"
    local.mkdir(parents=True, exist_ok=True)
    classical.save_predictions(local / "rain_improved_validation_predictions.csv", prediction)
    forecast_mask = main_masks["forecast_only"] & main_masks["feature_ready"]
    forecast = classical.predict(improved, all_features.loc[forecast_mask], observations.loc[forecast_mask])
    classical.save_predictions(local / "rain_improved_retrospective_forecasts.csv", forecast)
    plot_diagnostics(y, predictions, metrics, monthly)
    pd.DataFrame(rows).to_csv(OUT / "selection_folds.csv", index=False)
    monthly.to_csv(OUT / "monthly_metrics.csv", index=False)
    calibration_rows = [{"model": name, **row} for name, p in predictions.items() for row in reliability_table(y, p)]
    pd.DataFrame(calibration_rows).to_csv(OUT / "reliability.csv", index=False)
    baseline_before = json.loads((prep.ROOT / "docs/forecasting/classical_24h.json").read_text())
    expected_brier = next(row["brier_score"] for row in baseline_before["scores"] if row["output"] == "rain_event")
    if not np.isclose(metrics["original_logistic"]["brier_score"], expected_brier, rtol=1e-8):
        raise ValueError("Original-model reproduction differs from its recorded Brier score")
    if hashlib.sha256(prep.DATA.read_bytes()).hexdigest() != fingerprint:
        raise RuntimeError("Raw source changed during the rain experiment")
    report = {"input_sha256": fingerprint, "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
              "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
              "horizon_hours": 24, "event": "Target hourly total precipitation > 0.1 mm; proxy for rain",
              "candidate_configs": CONFIGS, "diagnostic_ablation_configs": DIAGNOSTIC_CONFIGS,
              "diagnostic_ablation_policy": "Added after the first development comparison to investigate feature/penalty changes; excluded from candidate selection and not evaluated on 2025",
              "fold_blocks": manifests, "selection_objective": "Lowest pooled pre-2025 held-out Brier score, sample weighted",
              "selection_scores": selection_scores, "selected_candidate": selected,
              "shared_feature_columns": list(features.columns),
              "rain_feature_columns": list(selected_model._features(evaluation_features).columns),
              "diagnostic_threshold_selection": diagnostic_threshold,
              "final_blocks": block_manifest(features, labels, final_masks),
              "2025_metrics": metrics, "2025_threshold_metrics": cutoffs,
              "retrospective_forecast_rows": len(forecast), "original_reproduced": True, "other_outputs_unchanged": True,
              "probability_check": "All returned probabilities finite and in [0, 1]; persisted-model predictions agree",
              "experiment_gate": {"beats_original_brier": metrics["selected"]["brier_score"] < metrics["original_logistic"]["brier_score"],
                                  "beats_training_frequency_brier": metrics["selected"]["brier_score"] < reference},
              "deployment_status": "Offline experiment only; no live or registry promotion",
              "limitations": ["All 2023-2025 was explored; 2025 is development comparison, not untouched testing.",
                              "Only two pre-2025 selection folds; strong dependence within rain episodes limits effective sample size.",
                              "Weather-only inputs omit pressure/cloud/radiation predictors and numerical weather forecasts.",
                              "Publication delay and historical/live source mismatch remain unresolved.",
                              "No change to event definition or removal of dry spells; precipitation phase is unknown.",
                              "Diagnostic F2 cutoff is not a validated hazard-alert policy."]}
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (OUT / "report.json").write_text(content, encoding="utf-8")
    (artifact_dir / "metadata.json").write_text(content, encoding="utf-8")
    print(json.dumps({"selected": selected, "metrics": metrics, "gate": report["experiment_gate"], "cutoffs": cutoffs}, indent=2), flush=True)


if __name__ == "__main__":
    main()
