import json
import joblib
import numpy as np
import pandas as pd

from .common import ROOT, artifact_path
from .data import METRICS, features_for, sequence_array, seasonal_naive, encoded_observations
from .models import ridge_predict, statistical_predict, lstm_predict


def forecast(frame):
    registry_path = ROOT / "models/registry/current.json"
    if not registry_path.exists():
        raise ValueError("Train models before running a forecast")
    registry = json.loads(registry_path.read_text())
    features, fill_flags = features_for(frame, fill_hours=2)
    effective = frame.copy(deep=True)
    non_rain = [column for column in effective if column != "precipitation"]
    effective[non_rain] = effective[non_rain].ffill(limit=2)
    sequences = sequence_array(features)
    position = len(frame)-1
    if not features.iloc[-1].notna().all() or not np.isfinite(sequences[-1]).all():
        raise ValueError("Latest feature window is incomplete; refusing stale or invented forecast")
    outputs, artifacts = {}, {}
    for metric, selected in registry["selections"].items():
        relative = selected["artifact"]
        if relative not in artifacts:
            saved = joblib.load(artifact_path(relative) / "models.joblib")
            if saved["feature_columns"] != list(features.columns):
                raise ValueError("Forecast feature schema differs from registry")
            artifacts[relative] = saved
        saved = artifacts[relative]
        family = selected["family"]
        key = (relative, family)
        if key not in outputs:
            if family in ("ridge", "ridge_rain_logistic", "ridge_rain_trees", "ridge_wind_flow", "ridge_wind_trajectory"):
                values = ridge_predict(saved["ridge"], features.iloc[[-1]])
                if family == "ridge_rain_logistic":
                    values[:, -1, -1] = saved["rain_24h"].predict_proba(features.iloc[[-1]])[:, 1]
                elif family == "ridge_rain_trees":
                    values[:, -1, -1] = saved["rain_tree_24h"].predict(features.iloc[[-1]])
                elif family in ("ridge_wind_flow", "ridge_wind_trajectory"):
                    from .wind import flow_features
                    wind_inputs = flow_features(features.tail(72)).iloc[[-1]]
                    if wind_inputs.isna().any(axis=None):
                        raise ValueError("Incomplete recent wind history for the +24h direction forecast")
                    if family == "ridge_wind_trajectory":
                        values[:, :, 6] = saved["wind_trajectory"].predict(wind_inputs)
                    else:
                        values[:, -1, 6] = saved["wind_flow_24h"].predict(wind_inputs)
            elif family in ("ridge_rain_climate", "lstm_rain_climate"):
                from .rain_climate import climate_predictions, add_rain_climate
                climate = climate_predictions(saved["rain_climate"], frame.index[[-1]])
                base = (ridge_predict(saved["ridge"], features.iloc[[-1]]) if family == "ridge_rain_climate"
                        else lstm_predict(saved["lstm"], sequences[[-1]]))
                values = add_rain_climate(base, climate)
            elif family == "rain_regime":
                values = ridge_predict(saved["ridge"], features.iloc[[-1]])
                values[:, :, [2, 7]] = saved["rain_regime"].predict(features.iloc[[-1]])
            elif family.startswith("boost_preserve_"):
                from .hourly_boost import with_final_lead
                x = features.iloc[[-1]]
                values = with_final_lead(saved["hourly_boost"].predict(x), x, family.removeprefix("boost_preserve_"), saved)
            elif family in ("hourly_boost", "wind_vector_blend"):
                values = saved["hourly_boost"].predict(features.iloc[[-1]])
                if family == "wind_vector_blend":
                    from .wind import blend_bearings, flow_features
                    wind = saved["wind_trajectory"].predict(flow_features(features.tail(72)).iloc[[-1]])
                    values[:, :, 6] = blend_bearings(values[:, :, 6], wind)
            elif family == "sarimax":
                values = statistical_predict(saved["sarimax"], frame.index[[-1]], encoded_observations(effective).iloc[[-1]].to_numpy())
            elif family == "lstm":
                values = lstm_predict(saved["lstm"], sequences[[-1]])
            elif family == "seasonal_naive":
                values = seasonal_naive(effective, [position])
            else:
                raise ValueError(f"Unrecognized model family in the registry: {family}")
            if not np.isfinite(values).all():
                raise ValueError("Selected model returned nonfinite forecasts")
            outputs[key] = values[0]
    rows = []
    for horizon in range(1, 25):
        row = {"issue_time": frame.index[-1].isoformat(), "target_time": (frame.index[-1]+pd.Timedelta(hours=horizon)).isoformat(), "horizon": horizon}
        for col, metric in enumerate(METRICS):
            selected = registry["selections"][metric]
            if str(horizon) in selected.get("daily_repeat_horizons", {}):
                row[metric] = float(effective[metric].iloc[position + horizon - 24])
            else:
                value = outputs[(selected["artifact"], selected["family"])][horizon-1, col]
                if "daily_repeat_weight" in selected and horizon <= selected.get("daily_repeat_until", 24):
                    weight = selected["daily_repeat_weight"]
                    previous_day = effective[metric].iloc[position + horizon - 24]
                    value = (1 - weight) * value + weight * previous_day
                row[metric] = float(value)
        rows.append(row)
    wind = registry["selections"].get("wind_direction_10m", {})
    if wind.get("gfs_weight"):
        from .vintage_wind import blend_wind, reference_for_frame
        reference = reference_for_frame(frame)
        if reference["applied"]:
            base = np.array([row["wind_direction_10m"] for row in rows])
            angles = blend_wind(base, np.asarray(reference["directions"]), wind["gfs_weight"])
            for row, angle in zip(rows, angles):
                row["wind_direction_10m"] = float(angle)
    return rows, registry, features, int(fill_flags.to_numpy().sum())
