"""Compare fixed +24h challengers on the 2025 development year."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from agentweather.common import ROOT, artifact_path, write_json
from agentweather.data import load_history, features_for
from agentweather.models import ridge_predict


def main():
    data, digest = load_history()
    features, _ = features_for(data)
    future = data.shift(-24)
    valid = features.notna().all(axis=1) & future.notna().all(axis=1)
    boundary = pd.Timestamp("2025-01-01", tz="UTC")
    train = valid & (data.index + pd.Timedelta(hours=24) < boundary)
    test = valid & (data.index >= boundary)
    x = features.loc[test]
    registry = json.loads((ROOT / "docs/final_holdout/registry.json").read_text())
    def bundle(metric):
        return joblib.load(artifact_path(registry["selections"][metric]["artifact"]) / "models.joblib")
    rain = (future.precipitation > .1).astype(float)
    direction = np.deg2rad(future.wind_direction_10m)
    calm_mask = future.wind_speed_10m >= .5
    configuration = dict(n_estimators=80, min_samples_leaf=40, max_features=.6, random_state=17, n_jobs=2)
    rain_model = ExtraTreesRegressor(**configuration).fit(features.loc[train], rain.loc[train])
    wind_train = train & calm_mask
    vectors = np.column_stack([np.sin(direction.loc[wind_train]), np.cos(direction.loc[wind_train])])
    wind_model = ExtraTreesRegressor(**configuration).fit(features.loc[wind_train], vectors)
    wind_xy = wind_model.predict(x)
    challenger_wind = np.rad2deg(np.arctan2(wind_xy[:, 0], wind_xy[:, 1])) % 360
    from agentweather.data import METRICS
    incumbent_wind = ridge_predict(bundle("wind_direction_10m")["ridge"], x)[:, -1, METRICS.index("wind_direction_10m")]
    incumbent_rain = bundle("rain_probability")["rain_24h"].predict_proba(x)[:, 1]
    actual = future.loc[test]
    windy = calm_mask.loc[test].to_numpy()
    def angular(pred):
        error = (pred - actual.wind_direction_10m.to_numpy() + 180) % 360 - 180
        return float(np.sqrt(np.mean(error[windy]**2)))
    def brier(pred):
        return float(np.mean((pred - rain.loc[test].to_numpy())**2))
    result = {"source_sha256": digest, "development_year": 2025, "train_rows": int(train.sum()),
              "evaluation_rows": len(x), "noncalm_evaluation_rows": int(windy.sum()), "settings": configuration,
              "rain_brier": {"training_frequency": brier(rain.loc[train].mean()), "incumbent": brier(incumbent_rain),
                             "extra_trees": brier(rain_model.predict(x))},
              "direction_angular_rmse_degrees": {"incumbent": angular(incumbent_wind), "extra_trees": angular(challenger_wind)}}
    folder = ROOT / "models/challengers_24h"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({"rain": rain_model, "wind": wind_model, "feature_columns": list(features.columns)}, folder/"trees.joblib")
    write_json(ROOT/"docs/model_comparison/challengers_24h.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
