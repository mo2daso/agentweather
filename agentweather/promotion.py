"""Evaluate a retrained model against the exact live configuration on paired hours."""
import json

import joblib
import numpy as np
import pandas as pd

from .common import ROOT, artifact_path, now_utc, write_json
from .data import METRICS
from .drift import model_error_result


def evaluate(metric, prediction, actual, speed):
    if not np.isfinite(prediction).all():
        raise ValueError(f"Invalid {metric} candidate")
    error = prediction - actual
    if metric == "wind_direction_10m":
        error = np.where(speed >= .5, (error + 180) % 360 - 180, np.nan)
    return {"rmse": float(np.sqrt(np.nanmean(error**2))),
            "mae": float(np.nanmean(abs(error))),
            "rmse_24h": float(np.sqrt(np.nanmean(error[:, -1]**2)))}


def improves(candidate, incumbent, baseline):
    return (candidate["rmse"] < .99 * incumbent["rmse"]
            and candidate["rmse"] < baseline["rmse"]
            and candidate["mae"] <= incumbent["mae"]
            and candidate["rmse_24h"] <= incumbent["rmse_24h"])


def selected_values(selection, families, column, gfs=None):
    values = families[selection["family"]][:, :, column].copy()
    daily = families["seasonal_naive"][:, :, column]
    weight = selection.get("daily_repeat_weight", 0)
    if weight:
        limit = selection.get("daily_repeat_until", 24)
        values[:, :limit] = (1 - weight) * values[:, :limit] + weight * daily[:, :limit]
    for horizon in selection.get("daily_repeat_horizons", {}):
        i = int(horizon) - 1
        values[:, i] = daily[:, i]
    if selection.get("gfs_weight"):
        if gfs is None or column != METRICS.index("wind_direction_10m"):
            raise ValueError("Missing verified GFS reference for the registered wind model")
        from .vintage_wind import blend_wind
        values = blend_wind(values, gfs, selection["gfs_weight"])
    return values


def select_live(report, directory, frame, features, seq, positions, actual, saved):
    from .holdout import family_predictions_for
    path = ROOT / "models/registry/current.json"
    previous = json.loads(path.read_text())
    blocks = frame.index[positions]
    split = blocks[-1].normalize() - pd.Timedelta(days=89)
    masks = {"selection": blocks + pd.Timedelta(hours=24) < split, "confirmation": blocks >= split}
    if min(mask.sum() for mask in masks.values()) < 24 * 60:
        raise ValueError("Insufficient complete hours in the two evaluation periods")
    if pd.Timestamp(report["train_last_target"]) >= blocks[0]:
        raise ValueError("Training labels overlap evaluation")
    candidate_families = family_predictions_for(saved, frame, features, seq, positions)
    climate = None
    if "rain_climate" in saved:
        from .rain_climate import climate_predictions
        climate = climate_predictions(saved["rain_climate"], blocks)
    relative = directory.relative_to(ROOT).as_posix()
    selections, decisions = {}, []
    for artifact in {s["artifact"] for s in previous["selections"].values()}:
        old = joblib.load(artifact_path(artifact) / "models.joblib")
        metadata = json.loads((artifact_path(artifact) / "metadata.json").read_text())
        if pd.Timestamp(metadata["train_last_target"]) >= blocks[0]:
            raise ValueError("Incumbent trained inside the comparison period")
        deployed = family_predictions_for(old, frame, features, seq, positions)
        for col, metric in enumerate(METRICS):
            incumbent = previous["selections"][metric]
            if incumbent["artifact"] != artifact:
                continue
            gfs = None
            if incumbent.get("gfs_weight"):
                from .vintage_wind import evaluation_reference
                gfs = evaluation_reference(blocks)
            def score(selection, families, mask):
                values = selected_values(selection, families, col, gfs)
                return evaluate(metric, values[mask], actual[mask, :, col], actual[mask, :, 5])
            options = ["ridge", "lstm", "sarimax"]
            if "hourly_boost" in saved:
                protected = "boost_preserve_" + metric
                options.append(protected if protected in candidate_families else "hourly_boost")
            if metric == "rain_probability":
                options += ["ridge_rain_trees", "ridge_rain_logistic"]
            if metric in ("precipitation", "rain_probability") and "rain_climate" in saved:
                options += ["ridge_rain_climate", "lstm_rain_climate"]
            if metric in ("precipitation", "rain_probability") and "rain_regime" in saved:
                options.append("rain_regime")
            if metric == "wind_direction_10m":
                options += ["ridge_wind_flow", "ridge_wind_trajectory"]
                if "wind_vector_blend" in candidate_families:
                    options.append("wind_vector_blend")
            candidates = [{"family": family, "artifact": relative} for family in options]
            if gfs is not None:
                candidates += [{**option, "gfs_weight": incumbent["gfs_weight"]} for option in candidates]
            if metric == "temperature_2m":
                candidates.append({"family": "ridge", "artifact": relative, "daily_repeat_weight": .5})
                candidates.append({**incumbent, "daily_repeat_weight": .5, "daily_repeat_until": 23})
            if metric == "relative_humidity_2m":
                candidates.append({"family": "ridge", "artifact": relative, "daily_repeat_weight": .30})
            if metric == "uv_index" and incumbent.get("daily_repeat_horizons"):
                candidates.append({"family": "ridge", "artifact": relative,
                                   "daily_repeat_horizons": dict(incumbent["daily_repeat_horizons"])})
            def fitted(option):
                return candidate_families if option["artifact"] == relative else deployed
            option_scores = [score(option, fitted(option), masks["selection"]) for option in candidates]
            development_incumbent = score(incumbent, deployed, masks["selection"])
            development_baseline = score({"family": "seasonal_naive"}, deployed, masks["selection"])
            eligible = [i for i, result in enumerate(option_scores) if improves(result, development_incumbent, development_baseline)]
            if climate is not None and metric in ("rain_probability", "precipitation"):
                selection_mask = masks["selection"]
                column = int(metric == "rain_probability")
                seasonal = evaluate(metric, climate[selection_mask, :, column], actual[selection_mask, :, col], actual[selection_mask, :, 5])
                eligible = [i for i in eligible if option_scores[i]["rmse"] < seasonal["rmse"]]
                if metric == "rain_probability":
                    frequency = float(saved["reference_targets"][:, -1, col].mean())
                    reference = np.mean((actual[selection_mask, :, col] - frequency)**2)
                    eligible = [i for i in eligible if option_scores[i]["rmse"]**2 < reference]
            best = min(eligible or range(len(candidates)), key=lambda i: option_scores[i]["rmse"])
            chosen = candidates[best]
            evidence = {}
            for name, mask in masks.items():
                evidence[name] = {"candidate": score(chosen, fitted(chosen), mask),
                                  "incumbent": score(incumbent, deployed, mask),
                                  "baseline": score({"family": "seasonal_naive"}, deployed, mask)}
            passed = all(improves(**record) for record in evidence.values())
            if climate is not None and metric in ("precipitation", "rain_probability"):
                rain_column = int(metric == "rain_probability")
                for name, mask in masks.items():
                    seasonal = evaluate(metric, climate[mask, :, rain_column], actual[mask, :, col], actual[mask, :, 5])
                    evidence[name]["seasonal_climate"] = seasonal
                    passed = passed and evidence[name]["candidate"]["rmse"] < seasonal["rmse"]
            if metric == "rain_probability":
                wet_frequency = float(saved["reference_targets"][:, -1, col].mean())
                for name, mask in masks.items():
                    climate_brier = float(np.mean((actual[mask, :, col] - wet_frequency)**2))
                    evidence[name]["training_frequency_brier"] = climate_brier
                    passed = passed and evidence[name]["candidate"]["rmse"]**2 < climate_brier
            if passed:
                rmse = evidence["confirmation"]["candidate"]["rmse_24h"]
                if chosen["family"].startswith("boost_preserve_"):
                    origin = saved["final_lead_models"][metric]
                    chosen["final_lead_origin"] = {"artifact": origin["artifact"], "family": origin["family"]}
                if chosen.get("gfs_weight"):
                    base = dict(chosen, gfs_weight=0.)
                    chosen["fallback_validation_rmse"] = score(base, fitted(chosen), masks["confirmation"])["rmse_24h"]
                chosen.update(validation_rmse=rmse, loss=rmse**2 if metric == "rain_probability" else rmse)
                if "daily_repeat_horizons" in chosen:
                    daily = candidate_families["seasonal_naive"][:, :, col]
                    for h in chosen["daily_repeat_horizons"]:
                        diff = (daily - actual[:, :, col])[masks["confirmation"], int(h)-1]
                        chosen["daily_repeat_horizons"][h] = float(np.sqrt(np.mean(diff**2)))
            selections[metric] = chosen if passed else incumbent
            mask = masks["confirmation"]
            prediction = selected_values(selections[metric], fitted(chosen) if passed else deployed, col, gfs)[mask]
            observed = actual[mask, :, col]
            persistence = frame.iloc[positions[mask]]["precipitation" if metric == "rain_probability" else metric].to_numpy()
            if metric == "rain_probability":
                persistence = (persistence > .1).astype(float)
            checks = {"persistence_rmse": evaluate(metric, persistence[:, None], observed, actual[mask, :, 5])["rmse"]}
            # Replay the +24h monitor on later, consecutive weeks using the earlier
            # period's RMSE as the expected error for this exact configuration.
            reference = evidence["selection"]["candidate" if passed else "incumbent"]["rmse_24h"]
            last_errors = prediction[:, -1] - observed[:, -1]
            if metric == "wind_direction_10m":
                last_errors = np.where(actual[mask, -1, 5] >= .5, (last_errors + 180) % 360 - 180, np.nan)
            week_checks = []
            for start in pd.date_range(split, blocks[-1] - pd.Timedelta(days=7), freq="7D"):
                week = last_errors[(blocks[mask] >= start) & (blocks[mask] < start + pd.Timedelta(days=7))]
                valid = week[np.isfinite(week)]
                if reference > 0:
                    ratio, action = model_error_result(valid / reference)
                    week_checks.append({"week": start.date().isoformat(), "n": len(valid), "ratio": ratio, "action": action})
            checks["weekly_model_drift_replay"] = week_checks
            if metric == "precipitation":
                wet = observed > .1
                checks["wet_hour_mae_mm"] = float(abs(prediction[wet] - observed[wet]).mean()) if wet.any() else None
                checks["always_dry_mae_mm"] = float(observed.mean())
                checks["wet_pairs"] = int(wet.sum())
            if metric == "uv_index":
                lit = observed > 0
                checks["positive_uv_mae"] = float(abs(prediction[lit] - observed[lit]).mean()) if lit.any() else None
            if metric == "rain_probability":
                checks["served_brier"] = float(np.mean((prediction - observed)**2))
            decisions.append({"metric": metric, "candidate": chosen["family"], "action": "accept" if passed else "retain_incumbent",
                              "comparison": evidence, "confirmation_checks": checks, "selection_trials": [
                                  {"configuration": option, "score": result} for option, result in zip(candidates, option_scores)
                              ]})
    registry = {"updated_at": now_utc(), "status": previous["status"], "selections": selections,
                "decisions": decisions, "input_sha256": report["input_sha256"],
                "validation": "Two chronological blocks, paired with the live incumbent at all 24 leads",
                "validation_first_issue": blocks[0].isoformat(), "confirmation_first_issue": split.isoformat(),
                "validation_last_issue": blocks[-1].isoformat()}
    write_json(path, registry)
    write_json(ROOT / "logs/training-comparison.json", registry)
    return registry
