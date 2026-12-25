# Faisalabad forecast audit, 25 December 2026

The signed-out dashboard showed the 21:00 PKT issue from [GitHub run 51811436790](https://github.com/mo2daso/agentweather/actions/runs/51811436790). The following comparison uses its 24 target hours. Reference forecasts were retrieved at 22:26 PKT, after the AgentWeather issue. They can include revisions and share Open-Meteo inputs with our system.

## What the eight forecasts looked like

| Output | AgentWeather range | Provider range | December 2023–2025 range |
| --- | ---: | ---: | ---: |
| Temperature (°C) | 8.99–18.48 | 11.7–17.5 | 3.3–25.3 |
| US AQI | 270.14–339.46 | 274–333 | 119–383 |
| Rain amount (mm/h) | 0–0.04 | 0–0 | 0–2.2 |
| Rain probability (%) | 2.6–11.8 | 0–1 | No archived probability target |
| Humidity (%) | 73.06–100 | 57–100 | 23–100 |
| UV index | 0–3.02 | 0–1.85 | 0–3.5 |
| Wind speed (m/s) | 1.61–1.9 | 0.46–1.81 | 0–5.06 |
| Wind direction (°) | 23.87–116.3 | 21–354 | 1–360 |

Each range summarizes a whole day. The mean absolute difference at matching timestamps was 1.21°C for temperature, 13.6 US AQI points and 99.0° for wind direction, using the shortest compass distance. Rain probability estimates differed by 8.9 percentage points on average. All 14 hours classified as nighttime by the weather provider had zero model UV. Winter winds in the archive span nearly the full compass, so the historical range says little about direction accuracy.

The dashboard labels a predicted US AQI peak of 339 as hazardous. An AQI category refers to the model estimate for the specified place and hour. Local station readings would provide an independent check. [AirNow index categories](https://www.airnow.gov/aqi/aqi-basics/) · [Open-Meteo weather data](https://open-meteo.com/en/docs) · [Air quality data](https://open-meteo.com/en/docs/air-quality-api)

Eight elapsed predictions across five distinct valid hours could be compared with subsequently retrieved provider estimates. Temperature mean absolute disagreement was 0.86°C and AQI was 15.53 points. Repeated target hours are correlated. The sample is too small for a live accuracy rating.

## Why did humidity reach 100%?

An exact replay from the saved Hopsworks feature row reproduced all 24 published humidity values. The underlying Ridge output exceeded 100% in eight hours, peaking at 106.41%; the forecast pipeline capped each at 100%. For those same eight hours the provider estimated 94–100%, so very humid air was plausible. Measured conditions at the city station remain unknown. Across the entire window, AgentWeather predicted 100% in eight hours and the provider predicted it in four. The largest discrepancy came at 15:00 PKT on 26 December: 73.1% versus 57%. Mean signed disagreement was +5.8 percentage points.

A second Ridge model trained on a smoothed logit of humidity used the same training features and 2025 chronological validation window. Near saturation (actual humidity at least 95%), MAE improved from 5.63 to 5.13 points, but overall RMSE increased from 7.84 to 8.54 and +24h RMSE increased from 8.50 to 9.19. We rejected the logit model. A separate candidate combined 70% of the Ridge forecast with 30% of the humidity from the same hour the previous day. Its 24-lead RMSE improved by 4.67% on 2025 validation, 4.40% in January–June 2026, 6.67% in July–November and 3.97% across 408 December issue windows. All four periods also passed the MAE and final-lead checks. We tested persistence and daily-repeat alternatives for all eight outputs. Only humidity passed the promotion criteria. [Scores for all eight outputs and all four periods](model_comparison/persistence_candidates.csv).

## Reloaded models

The pre-update registry was replayed on 4,320 complete issue windows in January–June 2026. Error below is RMSE at +24 hours. Ridge, SARIMAX and LSTM were reloaded during evaluation. Wind direction uses angular RMSE on non-calm targets. The final column counts the 24 horizons at which the selected configuration beat the previous-day baseline using the same error measure.

| Output | Model | Daily repeat | Better horizons |
| --- | ---: | ---: | ---: |
| Temperature (°C) | 2.05 | 2.21 | 24/24 |
| US AQI | 26.11 | 30.49 | 24/24 |
| Rain amount (mm/h) | 0.20 | 0.27 | 24/24 |
| Rain probability (%) | 18.06 | 24.63 | 24/24 |
| Humidity (%) | 8.16 | 8.98 | 24/24 |
| UV index | 0.52 | 0.58 | 5/24 |
| Wind speed (m/s) | 1.02 | 1.34 | 24/24 |
| Wind direction (°) | 75.79 | 82.49 | 24/24 |

For rain probability, the displayed RMSE is in percentage points against a binary wet-hour outcome. Precipitation beat the baseline on RMSE while its +24-hour MAE was higher (0.072 versus 0.052 mm/h). Both results matter when most hours are dry.

## UV change

The previous Ridge UV model beat daily repetition at only five horizons in the January–June replay. Using the registered UV artifact’s **2025 development** scores, we selected the previous day’s same-hour UV for leads +3 through +21 and retained Ridge elsewhere. This uses only information available at forecast time. Across all 24 leads, UV RMSE fell from 0.817 to 0.584 on development, from 0.911 to 0.567 in January–June 2026, and from 0.737 to 0.444 across 3,648 July–November issues. Those periods were previously inspected; these are retrospective comparisons. A side-by-side serving check preserved every value for the other seven outputs. The ledger records the chosen method for each UV lead.

## Response times

Two navigations to the already-running public deployment rendered the forecast in 8.88 and 6.45 seconds from the test browser. A local load and inference check took 0.77 seconds before and 0.60 seconds after the UV change. These are individual samples on different infrastructure. The 21:03 hosted run published at 21:12:30 PKT, including runner setup, model restoration, data collection, four agents and cloud writes. The public page checks for new data every minute, and immutable forecast files can be reused between checks.

## Release check at 23:00 PKT

The public CSV matched all 192 Feature Store-backed values from [registry version 3 serving run](https://github.com/mo2daso/agentweather/actions/runs/51825326852). The 24 hourly humidity estimates ranged from 70.05% to 99.70%. The matching provider forecast ranged from 57% to 100%, with a mean absolute difference of 6.82 percentage points. Fourteen nighttime UV estimates were zero. The wind-direction forecasts differed from the provider by an average of 106.63° at matching hours. These are comparisons between forecasts made before the target hours elapsed.

We also tested adding the wind direction available at issue time to the first three hourly predictions, selecting the weight on 8,736 development issues. The lowest angular RMSE occurred at zero added weight. The retained model's first-three-hour mean angular error was 22.74° in January–June, 19.27° in July–November and 19.74° across the December issues, excluding target winds below 0.5 m/s.
