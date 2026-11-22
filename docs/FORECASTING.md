# Preparing the forecasting experiment

The first experiment predicts the hourly value **24 hours after an issue time**. If the issue time is Monday at 10:00, its label is Tuesday at 10:00. This is one forecast horizon. Producing all of the next 24 hourly values is still separate work.

## What was built

`scripts/prepare_forecasting.py` verifies the historical CSV against its audit fingerprint, validates the source schema, and creates local training tables. It does not change the original CSV. Aggregate results and the feature schema are saved under `docs/forecasting/`; the full tables stay out of Git.

The run contains 26,304 source hours, 96 features, and eight labels. Of these hours:

| Use | Rows | Explanation |
| --- | ---: | --- |
| Training | 17,352 | Issue times in 2023-2024 whose labels are also before 2025 |
| Development validation | 8,736 | Issue times in 2025 with known +24h labels |
| Boundary exclusion | 24 | Late-2024 issue times whose labels enter 2025 |
| Forecast only | 24 | Final issue times with unknown +24h labels |
| Feature warmup | 168 | First week lacks the required earlier observations |

All 2023-2025 data was inspected during EDA. These are development splits. A separate, uninspected period is needed for the final test.

## Cleaning and missing data

- Keep genuine zero precipitation and UV values. No source values are filled, clipped, or removed.
- Preserve the unusual warming, cooling, AQI plateau, and dry spell documented in [EDA.md](EDA.md). Temperature changes of at least 6 C get a review flag; this is not a rejection rule.
- Reject duplicate, unordered, missing, or non-hourly timestamps and impossible humidity/direction/nonnegative-field values. Leave source accuracy questions open.
- Insert missing timestamps onto the hourly grid with unknown values. Otherwise, a row shift could accidentally mean 25 hours instead of 24.
- Keep missing measurements as unknown. A training example is eligible only if every required feature and label exists. A rolling average requires its complete window. No interpolation or backward filling is used.
- Keep the final 24 hours for forecasting. If their features are incomplete, a later forecast runner must skip the affected forecast and log the failure. Live ingestion and its logging are not implemented here.

This conservative exclusion policy is the first implemented missing-data policy. It is sufficient for the current complete archive, but a live outage policy still needs validation.

## Features, in simple terms

A **feature** is an input the model can use. A **target** is the future value it should learn to predict.

- Calendar inputs describe the issue and target hour, weekday, and month in Pakistan time. Target calendar values are already known at the issue time.
- A **lag** is an earlier observation: 1, 24, or 168 hours ago.
- A **rolling mean** is an average of the most recent 3 or 24 hours, ending at the issue hour.
- A **change feature** subtracts the value 1 or 24 hours ago from the current value. Since the timestamps are hourly, the one-hour difference also describes change per hour.
- Sine/cosine pairs represent the hour, month, and wind direction around a circle. This keeps 359 and 1 degrees close together. Raw direction degrees are not averaged.

There are 14 calendar features, 80 numeric/circular features, and two review/calm flags. Wind direction remains encoded during calm hours; a calm flag identifies them. Direction scoring excludes cases where either the target wind or baseline issue-hour wind is below 0.5 m/s. This is an experiment convention.

Every measurement feature uses data at or before issue time t. The target uses t+24. Changing future observations must not change features at t; an automated test checks this. Unknown future rain labels stay unknown.

## Rain occurrence and probability

For this first experiment, a wet hour means **target hourly precipitation > 0.1 mm**. Exactly 0.1 mm counts as dry. This fixes one definition before model fitting and preserves the alternative thresholds explored in EDA for later sensitivity work.

The source field is total precipitation, which can include snow. The event is a precipitation-based proxy for rain; precipitation phase is not observed. It does not mean rain at any time in the next day, and 0.1 mm is not a hazard threshold.

The observed label is 0 or 1. A future classifier will estimate its probability. Historical probabilities are not invented.

## Daily seasonal naive baseline

A baseline is a simple forecast that trained models must compete with. The daily seasonal naive method repeats the value from the same hour on the previous day. At a +24h horizon, that is the observation at issue time t itself. Using t-24 instead would repeat a value two days before the target.

The benchmark is evaluated on the same 8,736 development-validation examples for every output:

| Output | MAE | RMSE | R-squared |
| --- | ---: | ---: | ---: |
| Temperature (C) | 1.425 | 1.948 | 0.949 |
| AQI | 25.176 | 36.466 | 0.539 |
| Hourly precipitation (mm) | 0.099 | 0.669 | -0.797 |
| Humidity (%) | 6.381 | 8.876 | 0.807 |
| UV Index | 0.218 | 0.601 | 0.919 |
| Wind speed (m/s) | 0.809 | 1.108 | -0.414 |

MAE is average absolute error; RMSE gives larger errors more weight. R-squared compares squared errors with variation around the validation target mean. Negative values show why daily repetition alone is inadequate for rain and wind. The validation mean is a scoring reference, not an available forecasting method.

Wind direction has circular MAE **53.96 degrees** and circular RMSE **70.72 degrees** on 8,267 non-calm pairs. Ordinary degree metrics are also exported for the brief, but the wrap at north makes them misleading; circular errors are the useful direction comparison.

Repeating yesterday's wet/dry event produces probabilities of only 0 or 1 and a **Brier score of 0.07509**. A second baseline uses only the training wet-hour frequency, approximately **5.03%**, and gets **0.04608**. Brier score is the average squared difference between a probability and its observed 0/1 outcome; lower is better. Neither baseline is evidence of calibrated, useful wet-event alerts. Wet precision and recall at 0.5 are exported as well.

Full-precision results and the input fingerprint are in [baseline_24h.json](forecasting/baseline_24h.json) and [baseline_24h.csv](forecasting/baseline_24h.csv).

## Limits before deployment

This is an **offline reanalysis experiment**. It assumes the issue-hour record is already available. ERA5 is published after the represented weather time, so these results cannot be claimed as a real-time backtest. Historical/live product differences, actual availability times, and the unresolved EDA source questions must be checked before deployment. A causal row transformation alone does not solve publication delay.

The transformation can be reused after source normalization, but live source normalization, availability filtering, Hopsworks integration, and end-to-end parity are still pending.

## Reproduce

Using the existing EDA environment and audited history:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_forecasting.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

This writes `train_24h.csv`, `validation_24h.csv`, and `forecast_only_24h.csv` under `data/forecasting/`. Issue and target timestamps are explicit UTC columns. The forecast-only file has empty target cells and is not passed to training.

Implementation references: [pandas shift](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.shift.html), [pandas rolling](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.rolling.html), and [Open-Meteo historical data definitions](https://open-meteo.com/en/docs/historical-weather-api).
