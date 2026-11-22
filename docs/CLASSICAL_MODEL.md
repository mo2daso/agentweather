# First trained forecasting model

The first trained model is a local +24h forecasting experiment for Faisalabad. It uses the [prepared features and development split](FORECASTING.md). No model is registered, promoted, or deployed.

This page records the first experiment. The later [rain-probability investigation](RAIN_PROBABILITY.md) improves the rain classifier and saves a separate composite artifact while preserving the other forecasts. The original metrics below remain as the comparison record.

## What the models learn

**Regression** estimates a number, such as tomorrow's temperature at this hour. Ridge regression fits weighted combinations of the input features. Its regularization penalty discourages excessively large weights, which helps when lag and rolling features are strongly related.

One Ridge estimator predicts AQI, temperature, hourly precipitation, humidity, UV, wind speed, and sine/cosine components of wind direction. Direction is recovered from those two components with `atan2`, so crossing north is handled as a circular change. If the predicted vector is effectively zero, the experiment uses the issue-hour direction as a fallback.

**Classification** learns an event, such as whether precipitation exceeds 0.1 mm in the target hourly interval. Logistic regression estimates the probability of that event. It is a separate model from the precipitation-amount regression. Probability is exported as a fraction between 0 and 1.

**Scaling** puts input columns on comparable numerical scales. StandardScaler learns each feature's mean and spread from training rows only. The same saved transformation is applied to validation and forecast rows. Learning scaling statistics from validation would allow future data to influence training.

The first-run settings are Ridge alpha=10 and logistic C=1. They were fixed before this run; no hyperparameter search was performed. A nonconverged logistic fit fails the run rather than being silently accepted.

## Development results

The models fit 17,352 examples and are scored on the same 8,736 examples as the daily seasonal naive baseline. Training targets end at 2024-12-31 23:00 UTC; validation issue times start at 2025-01-01 00:00 UTC. All 2023-2025 history has been explored, so these scores are development results.

| Output | Baseline RMSE | Model RMSE | Baseline MAE | Model MAE |
| --- | ---: | ---: | ---: | ---: |
| AQI | 36.466 | 28.226 | 25.176 | 19.936 |
| Temperature (C) | 1.948 | 1.840 | 1.425 | 1.406 |
| Precipitation (mm per hour) | 0.669 | 0.494 | 0.099 | 0.102 |
| Humidity (%) | 8.876 | 8.497 | 6.381 | 6.400 |
| UV Index | 0.601 | 0.560 | 0.218 | 0.238 |
| Wind speed (m/s) | 1.108 | 0.889 | 0.809 | 0.666 |

AQI RMSE decreases by about 22.6%; temperature improves by about 5.5%. However, rain amount, humidity, and UV have slightly worse MAE. A lower RMSE can accompany a worse MAE because the model makes fewer large errors but more small errors. There is no evidence here that every output improved in every useful way.

Wind direction must be compared using wrapped angular errors. On the same 8,267 non-calm pairs, angular MAE improves from **53.96 to 50.93 degrees**, and angular RMSE from **70.72 to 67.07 degrees**. Detailed scores are recorded in [classical_24h.json](forecasting/classical_24h.json). Ordinary degree metrics are retained for completeness but do not determine model selection.

Rain probability Brier score is approximately **0.04620**, compared with **0.07509** for yesterday's wet/dry outcome and **0.04608** for the training-frequency probability. The trained classifier does not beat the stronger constant-probability reference. At a probability cutoff of 0.5, it detects only **4.02% of wet hours**. That cutoff is a diagnostic convention, not a chosen alert threshold. Probability calibration and useful wet-event alert performance have not been established. We should investigate the rain task before promoting a model.

Full-precision MAE, RMSE, R-squared, circular scores, Brier score, and wet-event precision/recall are saved in the result JSON. [classical_comparison.csv](forecasting/classical_comparison.csv) provides the numeric comparison. Its raw-degree wind row is an ordinary-score reference, not an angular comparison.

## Saved model and predictions

- The fitted scalers and estimators are saved locally in `models/classical_24h/model.joblib` with metadata. Reloaded predictions were checked against predictions before saving.
- Metadata records the source and artifact fingerprints, feature order, training/validation boundaries, settings, library versions, and limitations. Aggregate metadata is committed; model binaries stay out of Git.
- Validation predictions are saved locally with explicit issue/target times.
- A separate local file contains 24 retrospective predictions from the final 24 issue times. Each predicts its own +24h target. These are not a 24-hour trajectory from one issue time and are not current weather forecasts.
- Prediction bounds prevent negative AQI, precipitation, UV, or wind speed and constrain humidity to 0-100%. They do not alter source observations or labels. These same rules were applied before scoring.

## What remains

The results still assume the issue-hour archive record is available immediately. Real ERA5 publication delay is not simulated, and historical/live product differences remain unresolved. The unusual source patterns in EDA remain open questions.

Next work should establish source availability and a separate final-test period, check performance across seasons and wet events, and implement the statistical and LSTM comparisons. Producing all next-24-hour horizons, Hopsworks storage and registry, promotion rules, agents, monitoring, automated schedules, explainability, and the public dashboard are still pending.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv\Scripts\python.exe scripts/prepare_forecasting.py
.\.venv\Scripts\python.exe scripts/train_classical.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The recorded run used Python 3.11.9, scikit-learn 1.7.2, pandas 3.1.1, and NumPy 2.3.5. The dependency file allows compatible ranges; exact run versions are recorded in the metadata rather than claiming a fully locked environment.

Implementation references: [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html), and [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html).
