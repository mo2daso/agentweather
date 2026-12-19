# Current-data forecast check

On 4 December 2026 the local system collected recent Faisalabad inputs and ran the existing selected models through all four LangGraph nodes. The saved [check record](current_forecast_check.json) contains source URLs, retrieval times, units, raw-response SHA-256 fingerprints and forecast timestamps.

## What ran

- Two Open-Meteo responses were aligned on UTC timestamps: weather, and air quality/UV.
- The usable input window contained 251 hourly rows through 15:00 PKT on 4 December. All nine input fields were complete in this retrieval.
- Provider values with valid times after that cutoff were excluded from model inputs. The shared feature transformation created the lags, rolling averages and calendar features.
- The previously trained models generated 24 consecutive hourly targets, from 16:00 PKT on 4 December to 15:00 PKT on 5 December. No model was retrained or selected using this run.
- The graph produced two rule-based hazards, audience messages, a weather report and monitoring records. Text used the configured deterministic fallback because no LLM account is connected. A drift request was recorded locally; it did not launch cloud training.

These are actual execution results, not a claim that this dated snapshot remains current when opened later. The dashboard checks its timestamps when the page loads or the saved result is refreshed.

The run saved 192 forecast events (eight outputs across 24 hours), four agent decisions, 18 monitoring checks and two unconfigured-LLM fallback records. Five input comparisons requested review; all eight model-error checks reported insufficient matured forecasts. The local suite passed 73 tests, including current/historical/expired dashboard rendering, source capture preservation, mode separation, unit checks and invalid-target rejection. Syntax compilation also passed. The historical dataset fingerprint still matched the original audit.

## What the checks mean

**Provenance** means knowing where each input came from. Every retrieval saves new raw files rather than overwriting the previous response. A SHA-256 fingerprint identifies their contents. The latest manifest points to those files; the source data stays outside Git.

**Data leakage** happens when information from the future enters a prediction. This run filters inputs to the issue-hour cutoff and uses earlier values for lagged and rolling features. The raw API responses can contain later hours, but those hours do not enter our model inputs. The provider's past values are estimates retrieved now; this capture does not prove what was available at an earlier historical issue time.

**Freshness** asks whether a saved forecast still covers the next 24 future hours. Publication rejects missing, repeated or elapsed target hours and nonfinite or physically invalid outputs. The dashboard distinguishes historical replay, current-data forecasts and overdue updates. A newly generated historical replay stays historical.

**Data drift** means the input distribution has changed relative to training. It can reflect seasonality or a change of provider product; a flag alone does not establish that a model is wrong. **Model drift** concerns forecast error. It needs saved predictions matched to later outcomes. Current monitoring excludes historical replay records and waits for at least 24 matured +24h predictions per output.

Rain chance is a probability, not an accuracy score: 10% means an estimated 10% chance of precipitation above 0.1 mm in that target hour. US AQI is an index. Temperature, precipitation, humidity, UV, wind speed and wind direction each retain their documented units. Historical MAE/RMSE tables and saved Ridge SHAP explanations are presented separately from current forecast values.

## Limits and next work

This check establishes that current collection, feature construction, model inference, agent execution and local publication work together. It does not measure live forecast accuracy. The historical weather source is ERA5 reanalysis; current weather inputs come from the forecast API. Air-quality inputs are model estimates too. Errors measured against later provider estimates will describe agreement with that product, not independent station accuracy.

The frozen January-June 2026 evaluation and model weights are unchanged. Its rain-frequency benchmark limitation remains in the final report. Current-source performance needs prospective evaluation across more weather conditions, including wet hours.

For hourly updates, run the local PowerShell worker described in the README. An open dashboard checks for new saved results every minute. No hourly cloud schedule, Feature Store upload, authenticated LLM request or public dashboard deployment has been completed. Start the account steps in [CLOUD_SETUP.md](CLOUD_SETUP.md) with Hopsworks, then verify uploads and model downloads before enabling automation.
