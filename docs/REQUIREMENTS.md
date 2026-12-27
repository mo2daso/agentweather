# Project requirements

This checklist follows the supplied AgentWeather brief and the mentor's clarification that any suitable documented dataset for a Pakistani city may be used. Data exploration does not complete the forecasting system.

Statuses: **Done** means implemented and checked; **Partial** means some work exists; **Pending** means not implemented.

| Requirement | Status | Evidence or next work |
| --- | --- | --- |
| Git repository with incremental work | Done | Source, documentation, and checks are versioned in GitHub |
| Pakistani city and documented data sources | Done | Faisalabad; [dataset investigation](DATASET.md); Open-Meteo is among the mentor's expressly permitted dataset sources |
| Python implementation | Done | Collection and audit scripts use Python 3.11+ |
| Historical backfill | Done | All three archive groups passed exact readback in Hopsworks job 350348 |
| Collect live weather and pollutant data hourly | Done | [Current-data graph run](CURRENT_DATA.md) checked on 251 rows; immutable captures and freshness checks implemented; local hourly worker and browser rollover verified; hourly GitHub workflow enabled; Hopsworks scheduled execution 350618 started a GitHub run that published a new issue |
| Fuse and time-align sources to one record per timestamp | Done | Historical and current sources joined on UTC timestamps; current integration check completed; provider estimates remain distinct from station readings |
| Document and implement missing-data handling | Done | Bounded past-only filling for non-rain inputs, no target/rain filling, strict incomplete-window failure; [runtime policy](SYSTEM.md) and synthetic outage tests |
| Time features: hour, day, month | Done | Shared local transformation used for historical and current normalized sources |
| Rate-of-change and rolling-average features | Done | Shared past-only changes and complete-window means |
| Raw observations and features in Hopsworks Feature Store | Done | 34,680 historical hours verified in each group through 15 December 2026; hosted ingestion and writes succeeded in manual run 51782087154 |
| Historical and live data use the same feature pipeline | Done | Historical backfill readback passed. For the live 23:00 PKT issue on 25 December, recomputing 96 features for each of 24 hours from stored raw records matched the Feature Store within 5.7 × 10⁻¹⁴. Archive and live inputs use different provider products. |
| Targets shifted 24 hours ahead | Done | Eight explicit +24h labels; unknown labels remain missing; [preparation](FORECASTING.md) |
| Newest 24 hours used only for forecasting | Done | Unlabelled final 24 issue times excluded from training; runtime forecasts from the newest usable cutoff |
| Thorough EDA for every metric | Done | [Executed notebook](../notebooks/01_faisalabad_eda.ipynb) and [EDA findings](EDA.md); source limitations and follow-up questions remain documented |
| Statistical model: SARIMAX or Prophet | Done | SARIMAX AR(1) with calendar Fourier regressors fitted, convergence checked, and scored at all horizons |
| Classical model using scikit-learn | Done | Local Ridge regressions and revised logistic rain model trained, scored, saved, and reload-checked; [first results](CLASSICAL_MODEL.md), [rain investigation](RAIN_PROBABILITY.md) |
| LSTM using TensorFlow or PyTorch | Done | PyTorch LSTM trained for eight fixed epochs; 24-hour input sequences and all 24 future horizons evaluated |
| Chronological train/validation split | Done | 2023-2024 training, 2025 development validation, purged horizon boundary; frozen Jan-Jun 2026 evaluation completed |
| Compare every model against daily seasonal naive baseline | Done | [All-family, all-horizon scores](model_comparison/scores.csv), with correct same-hour offsets |
| RMSE, MAE, R-squared for each required output | Done | All eight outputs and 24 horizons scored; angular and probability measures retained |
| Hopsworks Model Registry | Done | Model bundles include UV, humidity and wind-speed updates. Promotion verifies the registered files by checksum |
| Promote new models only when validation improves | Done | Two chronological periods, daily baseline and +24h protection. [Wind-speed promotion](https://github.com/mo2daso/agentweather/actions/runs/51830230602) and [unchanged repeat](https://github.com/mo2daso/agentweather/actions/runs/51831122133). |
| Daily and drift-requested training | Done | Daily schedule at 05:17 PKT with hourly recovery after 06:17. Hosted training used 34,680 hours. A recorded drift request also ran through the hosted workflow. |
| Forecast all six groups, including rain probability and wind direction | Done | All eight outputs verified over 24 hours in the public deployment; prospective accuracy monitoring continues |
| Four agents in one LangGraph graph | Done | Forecast, Alert, Weather Report, Drift executed in a single graph |
| Shared state persists in Forecast Ledger | Done | Seven states seeded; restored history used by all four agents and new state verified in Hopsworks |
| Forecast Agent hourly after ingestion | Done | Scheduled Hopsworks execution 350618 dispatched GitHub run 51811436790, which loaded the registered models and published all 24 hours |
| Fixed hazard rules across all metric groups | Done | All six groups checked; AQI/UV sources and other project conventions documented; boundaries tested |
| Alerts for public, sensitive groups, outdoor workers | Done | Three audience messages generated; no claim of expert-validated alert usefulness |
| Weather report daily and after a new alert | Done | Persisted daily/signature-change logic and grounded deterministic report implemented |
| LLM API integration with proper fallbacks | Done | Confirmed a real model-unavailable fallback. After switching models, the [hosted test](https://github.com/mo2daso/agentweather/actions/runs/51826243039) generated accepted Alert and Weather Report text using the published forecast. |
| Data drift: live versus training features | Done | Seasonal KS thresholds replayed over 50 weeks, including 48 detections in 50 injected temperature shifts. |
| Model drift: recent forecast error versus validation error | Done | Archived error replay and hourly monitoring compare mature +24h errors with reference errors. The live monitor records insufficient evidence until 24 matched forecasts accumulate. |
| Drift alerts team and requests extra training | Done | [Issue #1](https://github.com/mo2daso/agentweather/issues/1) was assigned to mo2daso and verified in the recipient’s GitHub inbox. |
| Every agent decision is logged | Done | Non-LLM actions, skips and failures recorded in the local ledger |
| Forecast Ledger: time, metric, prediction | Done | 192 records in first run, including issue/target time, horizon, metric and model version |
| LLM logs: prompt, response, latency, status | Done | Unconfigured/failure/success paths implemented; simulated failures logged separately |
| Drift logs: time, metric, type, score, threshold, action | Done | Required fields retained; insufficient-data state explicit |
| All required logs stored in Feature Store | Done | Historical forecast, LLM, failure, drift and decision records verified during bootstrap; all 216 manual-run events read back. Scheduled agent decisions passed dashboard readback. The hosted provider rejection from run 51824178427 was independently read from the agent_calls and failures feature groups. |
| GitHub Actions hourly ingestion | Done | GitHub Actions runs ingestion and inference. The original deployment used a Hopsworks timer at minute 35. Continuity mode uses the independent HTTPS timer and GitHub schedule. On 25 December the feed published at 22:42:13 PKT and the open public page updated at 22:43:10 PKT |
| Free-hosted public Streamlit or Gradio dashboard | Done | [Faisalabad on Streamlit Community Cloud](https://agentweather-faisalabad.streamlit.app/) opened without signing in and displayed the Hopsworks forecast. |
| Dashboard shows 24-hour forecasts and weather report | Done | Daily report, dated hourly outlook and metric selectors verified on the public site. |
| Dashboard Agent Activity and alerts | Done | Signed-out checks opened the alert and agent panel with current hazards and audience guidance. |
| Dashboard EDA and SHAP/LIME explanations | Done | Historical EDA selector, figures and historical Ridge explanations are accessible from the public tabs. |
| Dashboard drift metrics/events and failed calls | Done | Public Monitoring tab provides review counts, drift thresholds, and failure and call records. |
| Final report: sources, imputation, models, issues/fixes | Done | [Final report](FINAL_REPORT.md) covers sources, cleaning, model comparisons, operational fixes and verification. |
| Final report: alert quality, drift detection, LLM failures | Done | Historical alert replay, issued-forecast outcome checks, drift replay and actual Groq success and failure are recorded in the final report. |
| Final submission is repository URL with dashboard URL and report inside | Ready to submit | Repository contains the [dashboard](https://agentweather-faisalabad.streamlit.app/) and [report](FINAL_REPORT.md). Share the repository URL with the evaluator. |

## Source clarification

The pasted technology list names OpenWeather and AQICN. The PDF permits available sources, and the mentor explicitly allows any complete, sufficient dataset, including Open-Meteo. We are using that clarification for historical source selection. These APIs are not implemented or marked complete merely because they appear in the brief.

The brief mentions both the next 24 hours and a 24-hour-ahead target. All 24 future hourly targets, the +24h comparison, and the local dashboard are now implemented. Public deployment is verified. Prospective accuracy monitoring continues.

## Verification of the current experiment

Daily training saves accuracy for each of the eight outputs at leads 1–24 and counts each configured hazard's hits, misses, false alarms and correct negatives at the actual target hour. The Actions summary shows the 24-hour lead, and the training artifact contains all leads. Review later ERA5/CAMS references separately from current-provider estimates. The operational hourly rain alert threshold is 10 mm; the 5 mm threshold used in monsoon experiments is a research target.

The local rain experiment verifies source fingerprints, chronological fit/calibration/evaluation boundaries, probability bounds, saved-model inference, and preservation of all other forecast outputs. It compares candidates using pre-2025 folds and treats 2025 as explored development data. A GitHub Actions test workflow is configured for pushes and pull requests; it does not implement scheduled ingestion or daily training. Its remote outcome must be checked separately.

The rain experiment's Brier comparison gate is diagnostic. It is not the required Hopsworks registry/promotion system, and its F2-selected probability cutoff is not a fixed hazard rule. No pending requirement is marked complete merely because an experiment produces local predictions.


## Local acceptance and deployment gates

The local hourly worker has completed a real hour change with two provider sources, 24 target hours, eight scalar outputs, 192 forecast records and decisions from all four agents. An already-open browser displayed the next window automatically. The current dataset uses US AQI. Raw station observations are not available in this archive.

The wind diagnostic compares +24h models by target-hour speed and Pakistan-time season. See [wind direction results](WIND_DIRECTION.md). The [separate rain evaluation](model_comparison/challenger_later_period.json) covers the newer rain candidate. The original frozen evaluation still identifies the original registry.

The published forecast uses the Hopsworks registry and shared ledger. The [operational results](FINAL_REPORT.md#operational-evaluation) include hosted training and alert outcomes.

## Hosted forecast check on 25 December 2026

At 19:44 PKT, the active hourly workflow had zero scheduled events since activation. Hourly forecasting was enabled and automatic training was disabled. The dashboard reader returned the [manual run](https://github.com/mo2daso/agentweather/actions/runs/51782087154). Its issue hour was 17:00 PKT, its state was created at 17:05:36 and its publication step finished at 17:09:14. Its 24 hourly targets spanned 18:00 on 25 December through 17:00 on 26 December. The feed contained 192 forecast records and decisions from Forecast, Alert, Weather Report and Drift. This was the last check before the Hopsworks backup timer was tested.


Hopsworks execution 350159 detected an existing verified issue and skipped dispatch. A one-time scheduled trial, execution 350618, fired at 21:03 PKT and started [GitHub run 51811436790](https://github.com/mo2daso/agentweather/actions/runs/51811436790). The dashboard reader returned the same run ID, the trigger `hopsworks_timer`, all four agent decisions and 192 forecast records. The immutable file's Hopsworks modification time was 21:12:30 PKT. The issue advanced from 20:00 to 21:00. Schedule 27651 is enabled at minute 35 of every hour.

The first regular check fired at 21:35:00 PKT. Execution 350184 finished successfully and identified run 51811436790 as already verified for the hour. It skipped a duplicate forecast. All 86 local regression tests passed.

The [production run with Groq](https://github.com/mo2daso/agentweather/actions/runs/51826488606) published at 23:24:18 PKT. The open signed-out dashboard showed the new calculation at 23:25:14 PKT without a reload. Its CSV matched all 192 published values. The Forecast Agent saved the 24 hours, Alert used Groq, Weather Report reused the daily report, and Drift kept the existing review request. Separate hosted tests exercised both text-generation branches. Public browser checks covered all eight forecast charts, 13 EDA figures, six explanation views, the hour lookup, and the CSV download.

## Overnight verification on 26 December 2026

The [hourly workflow](https://github.com/mo2daso/agentweather/actions/runs/51878299869) recovered the delayed daily job. [Training](https://github.com/mo2daso/agentweather/actions/runs/51878845210) ran from 06:40:13 to 06:45:14 PKT and retained all eight outputs. The [native daily event](https://github.com/mo2daso/agentweather/actions/runs/51906407710) arrived at 11:01:17 PKT and skipped the duplicate fit. The automatic [10:00 forecast](https://github.com/mo2daso/agentweather/actions/runs/51903723242) appeared in the Hopsworks dashboard feed at 10:39:06 PKT. The ledger contains 192 predictions and four agent decisions. The Weather Report agent reused the existing report.

Three attempts failed earlier. At 03:35 PKT the provider rejected a request at its daily quota. A second attempt for that hour and the following hour failed during Hopsworks storage operations. Subsequent runs recovered. The pipeline now saves validated provider responses across runners. During a temporary outage it can use a capture up to six hours old if it covers the new cutoff. The UI identifies the earlier retrieval and the quality audit excludes cached inputs from its outcome references. The storage worker retries transient HDFS errors, then reads back the committed rows before it publishes. The first post-fix forecast passed the dashboard reader. [Recovery run](https://github.com/mo2daso/agentweather/actions/runs/51908569482)

The public forecast page now groups the outlook into four six-hour periods and shows hourly US AQI colors and a compass for the selected forecast hour. The four periods, 24 AQI cells and compass rendered at 390 px and 1280 px without horizontal overflow. The deployed page also rendered all eight forecast charts, the EDA figure and the model explanation chart.

## Operation during a Hopsworks compute freeze

In continuity mode GitHub restores the selected weights and agent ledger from private checkpoints. The public dashboard receives dated forecasts from the feed branch in this repository. A separate job writes queued observations, features, predictions and decisions to Hopsworks and performs registry reconciliation. The original hourly, daily and drift workflows and model selection checks remain in use. The [hosted verification](FINAL_REPORT.md#hosted-verification) includes a forecast and full training run with cloud credentials disabled and the subsequent Hopsworks readback.
