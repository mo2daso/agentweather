# AgentWeather | Faisalabad forecast report

AgentWeather issues 24 hourly forecasts for US AQI, temperature, precipitation amount, rain probability, relative humidity, UV index, wind speed and wind direction. Each issue contains 192 predictions. The public dashboard shows the issue time, the forecast window in Pakistan time, the daily weather report and the decisions made by the four agents. [Public dashboard](https://agentweather-faisalabad.streamlit.app/)

| What the project brief asks us to report | Where to find the evidence |
| --- | --- |
| Data sources, alignment, unusual values and imputation | [Data](#data) and [EDA for every metric](EDA.md) |
| Model choices, time-based evaluation and comparison with the previous day | [Features and models](#features-and-models), [frozen evaluation](#separate-frozen-evaluation) and [per-output and per-lead scores](model_comparison/scores.csv) |
| Problems encountered and how they were resolved | [Issues and fixes](#issues-and-fixes) and [two-monsoon rain decision](#rain-model-selection-across-two-monsoons) |
| Agent performance, alert quality, drift and failed LLM calls | [Agents and monitoring](#agents-alerts-and-monitoring), [alert replay](#how-often-did-the-alerts-match-the-archive), [Faisalabad monitor results](#high-aqi-warnings-against-faisalabad-monitors) and [operational evaluation](#operational-evaluation) |
| Deployed system and automated delivery | [Dashboard and explanations](#dashboard-and-explainability), [hosted verification](#hosted-verification) and [requirements checklist](REQUIREMENTS.md) |

## Data

The selected city is Faisalabad at 31.41554 N, 73.08969 E. Open-Meteo supplies ERA5 weather reanalysis and archived CAMS US AQI, particulate concentrations, and UV. These are modelled grid-cell series, not independent city-station observations. Source coordinates, units, requests, retrieval times, and fingerprints are documented in [DATASET.md](DATASET.md), the historical audit, and manifests.

The 2023-2025 development archive has 26,304 aligned hourly records with no missing requested values or timestamps. All three years were explored. A separately collected January-June 2026 period supplies 4,344 source hours and 4,320 eligible full-trajectory evaluation examples. Its source responses and retrieval metadata are in [final_holdout/report.json](final_holdout/report.json).

The raw archive is preserved. Zero rain and nighttime UV remain valid zeros. Sharp temperature changes, the AQI plateau, and the long dry spell were retained and investigated instead of automatically deleted. Their unresolved source-processing explanations remain documented limitations.

The runtime can forward-fill non-precipitation inputs for at most two hours using past values only, records fill counts, and refuses incomplete required feature windows. It never fills rain or training labels. Missing historical timestamps are regularized rather than compressed into shorter row lags. The complete current archive needed no filling. This policy is tested on synthetic outages; no claim is made that a real outage has been independently validated.

Historical reanalysis is published later than its represented weather time. Retrospective scores assume issue-hour inputs are available and are not real-time backtests. Current collection uses currently available forecast-model estimates, with retrieval times recorded. Training/live product differences have not been validated away.

## Features and models

Hosted training reads raw observations, features and labels from Hopsworks, checks them against the shared transformation, and shifts the labels forward separately for each lead. Weather and air-quality inputs are joined by UTC hour. The shared transformation produces calendar/cyclic, current, lag, rolling-mean, and change features. Circular wind representations avoid treating north as a discontinuity. Inputs contain no future measurements. Labels cover horizons 1-24; training excludes labels reaching the 2025 validation issue-time block and excludes the newest unlabelled 24 hours.

Three families were actually fitted: Ridge, SARIMAX with AR(1) residuals and deterministic Fourier seasonality, and a PyTorch LSTM. The LSTM uses 24 input hours, 32 hidden units, eight fixed epochs, a fixed seed, and regression/BCE outputs. The initial improved logistic rain model remains eligible at +24h. Model artifacts, scalers, losses, settings, and fingerprints are stored locally; versions are recorded in [model_comparison/report.json](model_comparison/report.json).

Every family is compared with the same-clock-hour previous-day baseline for every output and horizon. For horizon h, that baseline is the observation at t+h-24, not always the observation at t. MAE, RMSE, and R-squared are exported; direction adds angular error and rain adds Brier score. Per-output experimental selection uses 2025 development scores and retains an incumbent unless validation improves. The Hopsworks registry version 1 bundle passed checksum verification on download. The subsequent hosted promotion and retention trials appear under Operational evaluation.

In the original frozen evaluation, the selected +24h families were Ridge for US AQI, temperature, humidity, UV and direction; LSTM for precipitation amount; SARIMAX for wind speed; and the improved logistic candidate for rain probability. Shorter rain horizons use the direct Ridge reference in that composite. Selecting on +24h does not prove the same family is optimal at every shorter horizon.

## Separate frozen evaluation

Selections and artifact fingerprints were frozen before the January-June 2026 evaluation. No fitting or reselection used that period. The dataset is now evaluated and must not be repeatedly used for future tuning while still being described as untouched.

| +24h output | Frozen selection RMSE | Daily-repeat RMSE |
| --- | ---: | ---: |
| US AQI | 26.112 | 30.487 |
| Temperature (C) | 2.049 | 2.214 |
| Precipitation (mm/hour) | 0.203 | 0.274 |
| Humidity (%) | 8.163 | 8.982 |
| UV Index | 0.517 | 0.584 |
| Wind speed (m/s) | 1.022 | 1.343 |
| Direction, angular degrees | 77.200 | 82.492 |
| Rain probability, RMSE | 0.18178 | 0.24627 |

Direction's angular comparison uses 4,208 non-calm target hours. Its ordinary degree R-squared is negative, and angular errors remain large. Rain amount and rain probability also have negative R-squared despite lower RMSE than daily repetition. This warns against claiming strong rain skill from one weak benchmark. The rain-probability Brier score is 0.03304 versus 0.06065 for daily repetition. A stronger reference using the fixed pre-2025 training wet frequency achieves approximately 0.03272, which is slightly better than the selected model. The earlier validation probability improvement therefore did not generalize over that constant reference on this holdout. The reference was added in a frozen-weight reproduction; no model was tuned or reselected. Live calibration still needs work. No claim of statistical significance is made.

The earlier [rain investigation](RAIN_PROBABILITY.md) distinguishes probability improvement from the cutoff trade-off. On 2025 development data, lowering the revised model's cutoff to 7.5% detected 56.3% of wet hours but precision was only 12.3%. That diagnostic cutoff was not adopted as a public alert rule.

## Agents, alerts, and monitoring

Four nodes execute in one LangGraph graph: Forecast, Alert, Weather Report, and Drift. Shared state and event IDs persist in SQLite. Cloud adapters preserve state/events across workers when configured. Replaying an identical run does not duplicate 192 forecast records (24 horizons by eight outputs).

The real local historical run produced 24 forecasts and two rule-based hazards. Alerts are provided for public, sensitive-group, and outdoor-worker audiences. AQI and UV categories have external references; other weather thresholds are explicit project conventions. Boundary checks passed in automated tests. This checks implementation, not expert-labelled alert usefulness. Public-alert precision, recall, and audience comprehension have not been evaluated against independent labels.

Weather reports run daily or after a hazard-signature change. Both text-producing nodes have deterministic fallbacks. The initial local run used two `fallback_unconfigured` calls. The hosted Alert Agent later fell back on a real Groq rejection. The old model returned HTTP 404 for both agents. Selecting `openai/gpt-oss-120b` from the account catalog restored both calls on the published Faisalabad inputs. On the next production run the Alert Agent logged a successful Groq call at 23:12:59 PKT. The Weather Report Agent reused the daily report. [Both-agent check](https://github.com/mo2daso/agentweather/actions/runs/51826243039) · [Production forecast](https://github.com/mo2daso/agentweather/actions/runs/51826488606). Simulated timeout and invalid-output tests verified failure logging and fallbacks; they are not real provider-failure statistics.

Data drift uses KS-statistic comparisons against training features. The first historical run flagged seven feature comparisons and left three below threshold. Seasonal context can explain some changes, so this is not evidence of seven operational incidents. Model drift explicitly returned insufficient data for all eight outputs because no matured forecast pairs existed in that first run. Tests verified that only matured +24h forecasts enter the error comparison and that a synthetic error increase requests training.

A 24-hour training-request cooldown prevents repeated requests in the local/shared ledger. Requests are logged for the team dashboard. GitHub delivers an assigned drift issue to mo2daso. The first assignment appeared in the recipient’s GitHub inbox. The recovery dispatch used the saved drift request and completed training.

## Dashboard and explainability

The Streamlit dashboard contains all eight forecast outputs, the news-style report, audience alerts and agent activity, drift/failure/LLM-call panels, EDA plots, and candidate explanations. It explicitly distinguishes the historical snapshot from current experimental data. Streamlit AppTest exercised all six tabs without exceptions.

SHAP LinearExplainer results are saved for the Ridge candidate's six continuous +24h outputs. Their base value plus all contributions was checked against the raw Ridge prediction. The dashboard identifies these as Ridge candidate explanations; they are not presented as explanations of selected LSTM or SARIMAX predictions, or as causal effects.

The app is deployed on Streamlit Community Cloud and opens without signing in. All three historical Feature Store groups passed full value comparisons for 26,304 hours each. All ten files downloaded from Model Registry version 1 matched the local bundle. [CLOUD_SETUP.md](CLOUD_SETUP.md) provides concrete bootstrap, secret, workflow, and deployment steps.

## Issues and fixes

A [current-data integration check](CURRENT_DATA.md) on 4 December 2026 ran all four agents against 251 newly retrieved hourly input rows and published 24 future targets. It retained immutable response files and fingerprints, validated provider units and forecast freshness, and separated historical replay records from current forecast-error monitoring. The dashboard now displays PKT dates, plain-language units and expandable technical records. The public deployment and subsequent checks are documented below.

- Interrupted historical downloads received retries and resumable validated monthly caching.
- UV's dimensionless empty unit was preserved instead of rejected.
- Unusual historical values were investigated and retained with documented uncertainty.
- Rain probability needed stronger regularization and a simpler weather feature design; false-alarm limitations remain explicit.
- A saved-LSTM check initially compared different batch sizes. Float32 kernels differed slightly; identical pre/post-save batches verified serialization correctly.
- SQLite context managers committed but did not reliably close handles on Windows. Explicit connection closing fixed file locks and restart-test cleanup.
- Windows registry paths were normalized for Linux workers without changing fitted weights.
- An older Hopsworks dependency range caused resolver backtracking. The 5.2 dependency plan resolves. A reference-table pickle was incompatible between pandas 3.1 and 2.3; numeric-array transport repacking preserved the original artifacts and produced identical Ridge, SARIMAX, LSTM and logistic predictions in isolated compatibility checks. The archive and registry have since passed authenticated readback.

The original 2023-2025 source fingerprint remains unchanged. The repository includes reproducible scripts, reports, test code, and the [requirements checklist](REQUIREMENTS.md), which distinguishes local completion from cloud and production work.

## Local hourly checks and rain model update

The January-June 2026 reproduction reloaded the original fitted models and reproduced the saved score table. The [frozen registry](final_holdout/registry.json) identifies those selections even after local training selects a newer model.

A two-hour replay ran the four agents at consecutive cutoffs. Both sets of 192 prediction records survived in the ledger, and replaying the second cutoff produced no duplicates. The second run reused the daily weather report and updated the hourly forecasts. The local hourly worker fetches new inputs while the computer is running. An open dashboard checks for saved updates every minute.

The +24h rain experiment compared the existing logistic model with an Extra Trees regressor. Each tree estimates rain frequency in groups of training hours with similar features. The ensemble averages those estimates. It trained on 17,352 examples from 2023-2024 with a gap at the 2025 boundary. On 8,736 development hours, Brier score improved from 0.04274 to 0.04223. Smaller Brier scores indicate probabilities closer to the observed wet/dry outcomes.

The fixed candidates then ran on 3,648 further issue hours from July through November 2026, including 119 wet target hours. The tree scored 0.03035, the previous rain model 0.03093, and training rain frequency 0.03187. The source is archived provider data. This evaluation measures a different period from the frozen January-June report; live performance still needs matched forecasts and outcomes. The tree competes in the registry for +24h rain only. Shorter horizons keep the existing Ridge predictions.

The wind candidate trained on non-calm hours and predicted sine and cosine components. Its angular RMSE was higher on both comparisons: 69.43° versus 67.68° on development data and 62.16° versus 62.04° on the later period. The local selection keeps Ridge for wind direction.

See the [development comparison](model_comparison/challengers_24h.json) and [later-period comparison with source fingerprints](model_comparison/challenger_later_period.json).

The [Faisalabad wind direction study](WIND_DIRECTION.md) reports errors by wind speed and season, and compares two additional +24h candidates against Ridge on matching hours.


### How often did the alerts match the archive?

We issued a forecast at 00:00 UTC every seventh day from July through November 2026. Each of the 22 windows covered the following 24 hours. We used the saved models and the same threshold rules as the dashboard, then checked whether the archived estimate crossed the same threshold anywhere in that window.

| Rule | Correct alerts | False alarms | Missed events |
| --- | ---: | ---: | ---: |
| US AQI at least 101 | 22 | 0 | 0 |
| High humidity | 5 | 1 | 3 |
| Very hot conditions | 0 | 1 | 0 |
| Very high UV | 0 | 0 | 1 |

The cold, low-humidity, heavy-rain and strong-wind thresholds had zero crossings on either side. We need examples of those events before estimating detection rates. Every sampled day crossed the AQI threshold, so cleaner days are also needed. These counts measure agreement with archived provider estimates at the daily-window level. Timing accuracy, station accuracy and message usefulness require separate checks. [Replay counts and input fingerprints](model_comparison/alert_replay.json)

## Public forecast audit

The [25 December audit](FORECAST_AUDIT.md) compares all eight public outputs with December history and the provider outlook, records early elapsed-hour errors, and reports UV validation and page timings.

## Operational evaluation

The training archive in Hopsworks contains 34,680 consecutive hours from January 2023 through 15 December 2026. Hopsworks job 351378 verified the raw, feature and label tables after adding 8,376 hours. Daily training extends the archive as new days mature. A 24-hour gap separates training labels from evaluation. Selection starts on 18 June 2026 and confirmation covers 16 September through 14 December. The team inspected these periods while developing candidates, so fresh issued forecasts provide the next independent check.

Each challenger must improve all-lead RMSE by more than 1% in both periods, beat yesterday’s same-hour forecast in both, and avoid a regression in MAE or +24h RMSE. Rain candidates also compete against seasonal frequencies. Only qualifying outputs change. The drift-triggered evaluation promoted wind speed to Ridge. A repeat retained every selection. The later temperature update blended Ridge and yesterday’s same-hour temperature for hours 1–23 and preserved the incumbent at hour 24. Its confirmation MAE fell from 1.27 to 1.07 °C. Registry readback verified the resulting files. [Wind-speed promotion](https://github.com/mo2daso/agentweather/actions/runs/51830230602) · [Retention trial](https://github.com/mo2daso/agentweather/actions/runs/51831122133) · [Temperature promotion](https://github.com/mo2daso/agentweather/actions/runs/51833149528)

| Output | Confirmation result over all 24 leads | Interpretation for Faisalabad |
| --- | --- | --- |
| US AQI | MAE 13.23 points, RMSE 22.28 vs 43.63 for yesterday | Largest relative improvement. Category uncertainty matters near a boundary. |
| Temperature | MAE 1.07 °C, RMSE 1.42 vs 1.62 | Improvement survives both periods. At +24h RMSE is 1.53 °C. |
| Humidity | MAE 4.68 percentage points, RMSE 6.13 vs 7.07 | Useful improvement over yesterday. |
| UV index | MAE 0.12 overall, 0.27 when observed UV is positive | Small RMSE advantage over yesterday. Nighttime zeros lower the all-hour error. |
| Wind speed | MAE 0.53 m/s, RMSE 0.71 vs 0.97 | Useful improvement over yesterday. |
| Wind direction | Mean angular error 43.75° at speeds ≥0.5 m/s | Broad orientation only. The new candidate gained 0.83% confirmation RMSE, below the promotion threshold. |
| Rain amount | MAE 0.069 mm/h overall, 0.86 mm/h on wet cases | RMSE beats yesterday but seasonal climatology narrowly wins. Dry hours dominate the aggregate. |
| Rain probability | Brier 0.02574 vs 0.02544 for training rain frequency | Weak. A new candidate improved the overall score but worsened the +24h result. |

The figures compare forecasts with later gridded provider estimates. [Scores, evaluation dates and data fingerprint](model_comparison/operational_selection.json)

Seasonal data-drift thresholds flagged 11 of 50 archive weeks, down from 50 of 50 with a single threshold. Adding 8 °C to the temperature signal produced 48 detections in those 50 weeks. The +24h forecast-error rule requested training in 10 of 96 metric-week checks. These are replay outcomes. The operational monitor waits for 24 mature forecast-error pairs per metric. A genuine ledger request was recovered through the hosted drift workflow and its assigned issue appeared in mo2daso’s GitHub inbox. [Drift notification](https://github.com/mo2daso/agentweather/issues/1)

The first issued-forecast audit covered 11 distinct issue hours. One complete 24-hour window had later ERA5/CAMS values: the AQI and high-humidity alerts both matched, with no other threshold crossed. Three complete windows could also be checked against later current-provider estimates. Overlapping windows and the small number of events limit conclusions about alert reliability. Future runs retain scores for each lead, the reference source and the number of matches. Wind evaluation separately saves each provider outlook as it was issued and pairs it with the project forecast after the archive becomes available.

## 26 December forecast review

The delayed daily fit ran automatically through its backup and kept all eight outputs. During the subsequent review we fitted gradient-boosted trees for all eight outputs, with the target hour and lead as explicit inputs. We also tested a conditional rainfall model and a circular wind ensemble. Each experiment compared errors on identical hours against the registered forecast. The confirmation block ran from 17 September to 15 December 2026. The two-block promotion rules stayed in force.

| Output | Result on the confirmation block |
| --- | --- |
| US AQI | Retained Ridge. Mean absolute error was 13.25 points. |
| Temperature | Retained the existing blend. Mean absolute error was 1.06 °C. The tree candidate increased day-ahead error. |
| Humidity | Promoted boosted trees in version 6. Mean absolute error fell from 4.70 to 4.28 percentage points. |
| UV | Version 7 uses boosted trees for leads 1–23. RMSE fell from 0.3054 to 0.2579; the existing day-ahead Ridge forecast is preserved. Positive-UV-hour MAE was 0.27. |
| Wind speed | Retained Ridge. Mean absolute error was 0.53 m/s. |
| Wind direction | Retained the existing model. The vector ensemble lowered angular RMSE from 60.90° to 60.59°, short of the 1% promotion margin. Served mean angular error was 44.42°. |
| Rain amount | Retained the LSTM. Wet-hour MAE was 0.69 mm/hour. Seasonal averages still had a lower overall RMSE. |
| Rain probability | Version 7 uses boosted trees for leads 1–23 and retains the previous day-ahead tree. Brier score fell from 0.02562 to 0.02372, beating the training rain-frequency reference of 0.02532. |

The reports distinguish archived evaluation from prospective forecast verification. At this review 21 previously issued forecast hours were available; only one complete alert window had matured against ERA5/CAMS. Repeated evaluation of the same seasonal periods is development evidence. Fresh archive outcomes provide the independent test of the new selections. [Scores and archive fingerprint](model_comparison/dec26_forecast_quality.json) · [Model promotion](https://github.com/mo2daso/agentweather/actions/runs/51909093419) · [Overnight operations](REQUIREMENTS.md#overnight-verification-on-26-december-2026)

## Faisalabad heavy-rain alert replay

Seven of the 2,928 hours from June through September 2026 reached 5 mm in the ERA5 reference grid. The deployed rain model missed all seven. An experimental station warning detected four at one hour of lead and raised false alerts for 30 other target hours. Eight of those false-alert hours were dry. The remaining 22 had some rain, with a maximum of 4.2 mm.

A stricter one-hour warning required agreement between the station model and either the satellite alert or a recent local station report of rain or thunder. With original receipt times, it retained the July 21 warning and the three consecutive August 2 hits, with ten false-alert hours. The satellite alert alone recorded three hits and five false hours. The stricter rule recorded one hit and six false hours in 2025 validation. Waiting for public file publication reduced its 2026 result to one hit and five false hours and lost the July 21 warning. The deployed forecast was retained. The same storms informed several experiments, so these results are retrospective.

## Hourly rain amount across all 24 leads

The comparison covered 2,160 issue times from 17 September through 15 December 2026. Each model predicted the same 24 subsequent hours, giving 51,840 forecast–target pairs. The targets came from the ERA5 city grid. A wet hour had more than 0.1 mm of rain. There were 60 distinct wet hours; their repeated predictions at different leads account for 1,321 pairs.

| Method | Overall RMSE (mm) | Wet-hour MAE (mm) | Dry/trace MAE (mm) |
|---|---:|---:|---:|
| Registered rain LSTM, replayed | 0.2255 | 0.6944 | 0.0465 |
| Training month/hour average | 0.2207 | 0.7571 | 0.0249 |
| Same hour on the previous day | 0.3645 | 0.7623 | 0.0264 |
| Calibrated GFS and model blend | 0.2195 | 0.7111 | 0.0249 |
| Similar historical weather conditions | 0.2260 | 0.7224 | 0.0228 |

The GFS blend beat both the LSTM and the seasonal average on overall RMSE at 18 of 24 leads. Both challengers increased wet-hour error. On 72 later forecast issues from 17–19 December, all targets through 20 December were dry or trace. That extension could check dry performance only. The LSTM remains the rain model.

## Rain model selection across two monsoons

In an earlier autumn replay, switching between the live LSTM and a GFS blend reduced wet-hour mean absolute error at nine leads (1, 2, 3, 4, 5, 7, 10, 14 and 15 hours ahead). We tested whether the lead choice could be made before seeing another monsoon. The sampled 2025 single-run GFS forecasts were unavailable, so we used the archived two-day-old GFS precipitation series in both seasons and refitted the blend. The switch used GFS rainfall guidance, local target hour and lead. The later ERA5 rain amount determined which cases counted as wet for evaluation.

**2025 selection.** We fitted the blend and wet-hour classifier on June and early July issues through 9 July and calibrated the switch threshold on 21 July–4 August. Each lead needed at least ten wet cases and lower wet-hour error than both the LSTM and the blend in each of two later blocks, 17 August–5 September and 8–29 September. Zero of 24 leads qualified. We froze the resulting rule before scoring 2026. [2025 selection results by lead and block](model_comparison/rain_lead_selection_2025.csv)

**2026 test.** From 1 June to 29 September, 2,901 issue times produced 69,624 forecast–target pairs. Of these, 2,568 had reference rain above 0.1 mm in the target hour. The other 67,056 were dry or trace. The same target hour can appear at several leads. These are replays of the registered model with historical inputs. [2026 results for all 24 leads](model_comparison/rain_lead_test_2026.csv)

| 2026 rain forecast | Wet-hour MAE | Dry/trace MAE | Overall RMSE |
| --- | ---: | ---: | ---: |
| Live LSTM | 1.215 | 0.138 | 0.476 |
| GFS blend | 1.323 | 0.064 | 0.470 |
| Switch at every lead | 1.303 | 0.066 | 0.468 |
| Switch only at qualifying leads | 1.215 | 0.138 | 0.476 |

All errors are in millimetres for one target hour. Switching at every lead reduced overall RMSE but increased wet-hour MAE by about 7%. Since no lead qualified in 2025, the selected rule used the LSTM at every lead in 2026. We kept the live rain model. The daily issued-forecast audit now records the count, MAE and RMSE for wet and dry/trace outcomes by lead and reference source. An empty group has a count of zero and no error estimate.

## Wind-direction update

A separate wind-direction change followed the earlier eight-output review above. The verified GFS blend reduced mean angular error from 44.42° to 42.85° on the confirmation block. [Wind comparison](model_comparison/gfs_vintage_trial.json)

## High AQI warnings against Faisalabad monitors

We kept the registered AQI model and its existing alert rules. A trial using recent monitor readings warned nine hours earlier before one smog episode, but it also produced 438 extra false warnings. Requiring agreement from three stations removed those extra warnings only when it also lost the earlier warning.

**Reference measurements.** We used 35,599 usable hourly PM2.5 readings from 12 Faisalabad stations, including GCU, DC Office and NTU. For each hour we took the median across at least two reporting stations. We then averaged at least 18 available hourly medians over the preceding 24 hours. A reference value of 225.5 µg/m³ or higher marked a hazardous particulate episode under the US PM2.5 breakpoints. This city estimate measures the particulate component of the project's broader US AQI forecast. Station data credit: Pakistan Air Quality Initiative (PAQI), Hawanama, CC BY 4.0. [Faisalabad monitoring network](https://hawanama.org/air-quality/faisalabad/) · [US EPA breakpoints](https://aqs.epa.gov/aqsweb/documents/codetables/aqi_breakpoints.html)

**Warning time and false alarms.** We replayed all 24 leads of the registered model on historical inputs. An episode began when the city estimate crossed the hazardous threshold after at least 24 consecutive hours below it. Warning time is the earliest lead that correctly predicted the onset hour. False warnings count individual forecast–target pairs, so the same hour can be counted at several leads. Times below are Pakistan time. The comparison concerns the hazardous category; the dashboard also alerts at lower AQI levels.

| Warning rule | 30 Nov 2026, 03:00 onset | 2 Dec 2026, 23:00 onset | False warnings, Nov–Dec test |
| --- | ---: | ---: | ---: |
| Registered model replay | 10 h | 24 h | 1,105 |
| Adjustment using recent published monitor readings | 19 h | 24 h | 1,543 |
| Same three stations high for two consecutive hours, assuming immediate access to the completed archive | 19 h | 24 h | 1,258 |
| Same three-station rule, using readings verified as published before issue time | 10 h | 24 h | 1,105 |

The 438 extra warnings covered 84 distinct target hours across 49 forecast issues. The completed archive shows sustained high readings before the November onset. Across 361 dated publications, we could not verify three stations' consecutive high readings by the issue time required for the 19-hour warning. On 22 fully observed clean days (city PM2.5 at or below 35.4 µg/m³ throughout), including two in the later test period, both the live replay and the rule tested with immediate access to hourly readings produced zero hazardous warnings. With only two qualifying smog onsets in the later test and no verified gain over live, the evidence supports using the monitors for evaluation and retaining the live forecast. [Dated publication archive](https://hawanama.org/api/v1/open/forecast/hourly/runs)

## Hosted verification

On 26 December 2026 the hourly workflow published its 19:00 PKT issue. Hopsworks readback returned 192 prediction records. Forecast saved the outlook, Alert evaluated hazards, Drift checked for changes, and Weather Report kept the saved daily report. At 19:12:03 PKT the already-open public page displayed the new issue without a manual refresh. The daily training workflow compared all eight challengers and retained every incumbent. Both full runs were manually dispatched for this deployment check. Separate timer-path checks then recognized the completed work and skipped duplicate jobs. [Hourly forecast](https://github.com/mo2daso/agentweather/actions/runs/51958421043) · [Daily training](https://github.com/mo2daso/agentweather/actions/runs/51958424762) · [Hourly duplicate check](https://github.com/mo2daso/agentweather/actions/runs/51959234216) · [Daily duplicate check](https://github.com/mo2daso/agentweather/actions/runs/51959231576)

On 27 December the hourly pipeline ran with Hopsworks credentials disabled. The public dashboard served the 17:00 PKT issue using the saved model weights and current provider inputs. The four agents recorded 192 predictions and their decisions. A full daily training run independently compared all eight outputs and retained the existing selections. We replayed an hourly checkpoint into Hopsworks and read the same forecast, record count and four decisions back. [Independent forecast](https://github.com/mo2daso/agentweather/actions/runs/52109866137) · [Training comparison](https://github.com/mo2daso/agentweather/actions/runs/52109129907) · [Hopsworks recovery](https://github.com/mo2daso/agentweather/actions/runs/52109489936)

With the Hopsworks hourly timer paused, cron-job.org dispatched the next forecast on 27 December at 18:07:10 PKT. GitHub generated the 18:00 issue at 18:08:45. At 18:09:37 the already-open Streamlit dashboard advanced automatically and displayed all four agent decisions. The 24 forecast hours covered 19:00 on 27 December through 18:00 on 28 December. A separate recovery test confirmed three queued windows had Hopsworks writeback receipts and retained the same model weights. [Independent hourly run](https://github.com/mo2daso/agentweather/actions/runs/52113092699) · [Recovery verification](https://github.com/mo2daso/agentweather/actions/runs/52111864817)

## Issued forecasts, 28 December 2026 to 1 January 2027

We scored 2,538 distinct issue–target pairs from 120 issued forecasts against the latest available Open-Meteo weather and CAMS air-quality estimates. The 109 target hours ran from 28 December at 05:00 through 1 January at 17:00 PKT. We kept the earliest issued version, required publication before the target hour and excluded future targets. The table gives mean absolute error, except for rain probability, which uses the Brier score against hourly precipitation above 0.1 mm. Wind direction uses the shortest angular difference and excludes reference speeds below 0.5 m/s (2,380 pairs). [Weather reference](https://open-meteo.com/en/docs) · [Air-quality reference](https://open-meteo.com/en/docs/air-quality-api)

| Output | All leads | 1–6 h | 7–12 h | 13–24 h |
| --- | ---: | ---: | ---: | ---: |
| Temperature (°C) | 0.75 | 0.58 | 0.81 | 0.80 |
| Relative humidity (percentage points) | 8.72 | 7.15 | 8.70 | 9.56 |
| US AQI (points) | 16.29 | 7.33 | 12.27 | 23.19 |
| Wind speed (m/s) | 0.50 | 0.43 | 0.58 | 0.50 |
| Wind direction (degrees) | 31.95 | 23.37 | 38.26 | 33.13 |
| Rain amount (mm/hour) | 0.0016 | 0.0014 | 0.0022 | 0.0013 |
| Rain probability (Brier) | 0.0002 | 0.0001 | 0.0002 | 0.0003 |
| UV Index | 0.057 | 0.055 | 0.053 | 0.060 |

The reference had zero hours above the rain-event threshold. These days tested dry-weather performance. No ERA5 weather values had arrived for these target hours when we checked.

**AQI.** The issued forecast averaged 6.16 points high against CAMS. On the later period (31 December through 1 January), repeating the last AQI available at issue time produced 15.47 points MAE, versus 11.64 for live. Ground monitors supplied a second check for severe particulate pollution. We took the city median where at least two monitors reported, then a 24-hour mean with at least 18 valid hours. Across 108 matched hours, this PM2.5 measure ranged from 65.5 to 170.6 µg/m³. None crossed the project's 225.5 µg/m³ hazardous particulate threshold. The broader US AQI model forecast hazardous levels in 289 overlapping issue–target pairs. These warnings lacked corroboration from the PM2.5 proxy. Monitor data courtesy of Pakistan Air Quality Initiative, Hawanama (CC BY 4.0). [Faisalabad monitors](https://hawanama.org/air-quality/faisalabad/)

**Wind.** We decoded the wind direction and speed in Faisalabad SYNOP reports, using each report's wind-unit indicator. The station comparison gave 37.54° angular MAE across 17 non-calm target hours and 1.20 m/s wind-speed MAE across 35 target hours. The temperature MAE at the same station was 2.23°C. During the later period, replacing live direction with the provider's saved issue-time forecast reduced grid-reference error from 49.39° to 14.16°. Against the seven matched non-calm station hours, the same switch increased error from 38.01° to 43.92°. The earlier period had favored the provider at the station (30.71° versus 37.19°). We retained the live models. [Station reports](https://www.ogimet.com/cgi-bin/getsynop?block=41630&begin=202612280000&end=202701011200)
