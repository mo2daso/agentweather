# AgentWeather implementation report

This report describes implemented work and measured evidence. A GitHub-hosted runner restored the registered Hopsworks models, generated a current Faisalabad forecast and published it to the dashboard feed. Both text agents passed authenticated Groq checks on 25 December. Prospective forecast accuracy evaluation is ongoing. The [public dashboard](https://agentweather-faisalabad.streamlit.app/) reads the Hopsworks feed. See the [dated workflow check](REQUIREMENTS.md#hosted-forecast-check-on-25-december-2026).

## Data

The selected city is Faisalabad at 31.41554 N, 73.08969 E. Open-Meteo supplies ERA5 weather reanalysis and archived CAMS US AQI, particulate concentrations, and UV. These are modelled grid-cell series, not independent city-station observations. Source coordinates, units, requests, retrieval times, and fingerprints are documented in [DATASET.md](DATASET.md), the historical audit, and manifests.

The 2023-2025 development archive has 26,304 aligned hourly records with no missing requested values or timestamps. All three years were explored. A separately collected January-June 2026 period supplies 4,344 source hours and 4,320 eligible full-trajectory evaluation examples. Its source responses and retrieval metadata are in [final_holdout/report.json](final_holdout/report.json).

The raw archive is preserved. Zero rain and nighttime UV remain valid zeros. Sharp temperature changes, the AQI plateau, and the long dry spell were retained and investigated instead of automatically deleted. Their unresolved source-processing explanations remain documented limitations.

The runtime can forward-fill non-precipitation inputs for at most two hours using past values only, records fill counts, and refuses incomplete required feature windows. It never fills rain or training labels. Missing historical timestamps are regularized rather than compressed into shorter row lags. The complete current archive needed no filling. This policy is tested on synthetic outages; no claim is made that a real outage has been independently validated.

Historical reanalysis is published later than its represented weather time. Retrospective scores assume issue-hour inputs are available and are not real-time backtests. Current collection uses currently available forecast-model estimates, with retrieval times recorded. Training/live product differences have not been validated away.

## Features and models

The shared transformation produces calendar/cyclic, current, lag, rolling-mean, and change features. Circular wind representations avoid treating north as a discontinuity. Inputs contain no future measurements. Labels cover horizons 1-24; training excludes labels reaching the 2025 validation issue-time block and excludes the newest unlabelled 24 hours.

Three families were actually fitted: Ridge, SARIMAX with AR(1) residuals and deterministic Fourier seasonality, and a PyTorch LSTM. The LSTM uses 24 input hours, 32 hidden units, eight fixed epochs, a fixed seed, and regression/BCE outputs. The initial improved logistic rain model remains eligible at +24h. Model artifacts, scalers, losses, settings, and fingerprints are stored locally; versions are recorded in [model_comparison/report.json](model_comparison/report.json).

Every family is compared with the same-clock-hour previous-day baseline for every output and horizon. For horizon h, that baseline is the observation at t+h-24, not always the observation at t. MAE, RMSE, and R-squared are exported; direction adds angular error and rain adds Brier score. Per-output experimental selection uses 2025 development scores and retains an incumbent unless validation improves. The Hopsworks registry version 1 bundle passed checksum verification on download. The subsequent hosted promotion and retention trials appear under Operational evaluation.

The selected +24h families are Ridge for US AQI, temperature, humidity, UV and direction; LSTM for precipitation amount; SARIMAX for wind speed; and the improved logistic candidate for rain probability. Shorter rain horizons use the direct Ridge reference in that composite. Selecting on +24h does not prove the same family is optimal at every shorter horizon.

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
