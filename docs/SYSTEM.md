# Running AgentWeather

The local system trains three model families, selects outputs using chronological validation, produces the next 24 hourly forecasts, and runs four LangGraph nodes. SQLite keeps local decisions, forecasts, shared state, LLM calls, failures, and drift events between runs. Hopsworks adapters and schedules are prepared but have not been connected to an account.

```mermaid
flowchart LR
  A[ERA5 and CAMS archive] --> B[Validate and align UTC hours]
  C[Current provider snapshots] --> B
  B --> D[Shared causal features]
  D --> E[Ridge, SARIMAX, LSTM]
  E --> F[Validation-selected experimental models]
  F --> G[Forecast node]
  G --> H[Alert node]
  H --> I[Weather Report node]
  I --> J[Drift node]
  J --> K[Persistent ledger and dashboard]
  J -. requested with cooldown .-> E
  D -. account setup pending .-> L[Hopsworks Feature Store]
  K -. account setup pending .-> L
```

## Local commands

From the repository folder, with Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python scripts/audit_history.py --download
.\.venv\Scripts\python.exe -m agentweather.train --epochs 8
.\.venv\Scripts\python.exe -m agentweather.run
.\.venv\Scripts\python.exe -m agentweather.explain
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Training writes local model artifacts and an experimental selection manifest under `models/`. Raw and processed datasets, binaries, credentials, and the SQLite ledger are ignored by Git. Aggregate scores, SHAP explanations, and a clearly labelled historical dashboard snapshot are versioned so that the dashboard can be reviewed without downloading models.

The historical input fingerprint must match the audit. Missing current inputs can be carried forward for at most two hours, using earlier values only. Precipitation is never filled, and an incomplete required window stops forecasting. Historical source values and all targets stay unchanged. The same feature function processes historical and current data.

`python -m agentweather.ingest` checks current provider collection without forecasting. Its output is labelled current model estimates, not station observations. A real collection check fetched 256 hourly rows. Retrieval time and valid time are distinct in provenance.

`python -m agentweather.run --live` requires the explicit environment flag `ALLOW_EXPERIMENTAL_LIVE=true`. This labels the run as experimental; it does not establish source compatibility or justify production promotion.

## What each family does

- Ridge fits a direct multi-output mapping for all 24 horizons. Numeric predictions are bounded to their physical ranges. Most rain-probability horizons use a bounded regression of binary events; these are not claimed to be calibrated.
- SARIMAX uses an AR(1) residual with daily and annual Fourier regressors. Parameters are fitted on training data only. Forecasting uses the corresponding closed-form AR(1) conditional mean, with no future weather measurements as regressors. A Gaussian model of binary rain events is an approximate reference, not a calibrated probability model.
- The PyTorch LSTM reads 24 hours of past inputs and outputs 24 future hours. It uses a regression loss for eight encoded numeric/directional components and binary cross entropy for rain. Eight epochs, a 32-unit hidden state, and a fixed seed were set before the final holdout evaluation. Scalers use training data only.

Wind direction is encoded as sine/cosine and decoded with `atan2`. Direction selection uses angular RMSE on target hours with wind speed at least 0.5 m/s. Ordinary degree metrics are retained for the brief but are not used to select direction models.

The earlier improved weather logistic rain model remains a candidate at +24h. The original frozen run selected it. The current training pipeline also compares an Extra Trees +24h rain model using the same validation Brier score. See the later comparisons in FINAL_REPORT.md. Horizons 1-23 use the Ridge candidate in that composite. The system does not imply that the +24h probability improvement was demonstrated for every shorter horizon.

All families are evaluated on the same 8,736 issue times and all eight outputs for horizons 1-24. Selection uses +24h RMSE, angular RMSE for direction, and Brier score for rain probability. The daily-repeat baseline remains eligible. Each output can retain a different model. The local registry replaces an incumbent only when its validation loss decreases under the same source fingerprint. This is an offline experimental registry, not a substitute for authenticated Hopsworks registration.

## Agent behaviour

The four nodes run in a single graph and share one serializable state. A run identifier combines mode, feature cutoff, source-response fingerprints, and registry contents. Repeating the same run returns persisted state and does not duplicate the forecast ledger. A new provider retrieval has its own provenance even when the cutoff hour is unchanged. Historical and current modes have separate report history, cooldowns and forecast-error evidence.

Forecast records contain issue/target times, metric, horizon, prediction, model family, and artifact version. The Alert node checks fixed rules for all six metric groups. Direction is context for wind alerts, not a hazard by itself. Public, sensitive-group, and outdoor-worker messages are separate.

AQI >=101 and UV >=8 reference the [AirNow categories](https://www.airnow.gov/aqi/aqi-basics/) and [US EPA UV scale](https://www.epa.gov/sunsafety/uv-index-scale-0). Temperature >=40 C or <=5 C, precipitation >=10 mm/hour, humidity >=90% or <=20%, and wind >=10 m/s are project thresholds, not Pakistani official-warning criteria. Rain-event labelling and diagnostic probability cutoffs are separate from hazard rules.

The Weather Report node writes once per local date and when the hazard signature changes. A signature change includes a cleared alert, so the report can reflect that clearance. Reports show their originating feature cutoff and may be reused during the same day.

With a configured Groq key and model identifier, Alert and Weather Report request JSON text. Every request logs its prompt, raw response, elapsed time, and status. Invalid schemas, unsupported numbers/links, and network failures use deterministic fallbacks and add a failure event. With no credentials, the status is `fallback_unconfigured`. This validator catches some unsupported outputs; it does not guarantee every possible factual or semantic error is detected.

Data drift compares up to 168 recent feature hours against training reference features using the two-sample KS statistic. A project threshold of 0.25 requests training. Model drift compares matured +24h forecast RMSE against the corresponding validation reference, with a project ratio threshold of 1.5 and at least 24 matches. Calm directions are excluded. Insufficient data is explicitly reported. The first historical run has no matured outcomes, so its model-drift results are unknown, not healthy.

Training requests have a 24-hour cooldown and are logged for the team dashboard. There is no configured external notification destination. GitHub Actions can dispatch a training workflow after a request once cloud setup and experimental automation are enabled. Seasonal variation and revised provider estimates can produce drift signals; these thresholds are not established operational false-positive guarantees.

## Testing and provenance

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q scripts tests agentweather streamlit_app.py
```

The runtime checks target alignment, daily-baseline offsets, sequence boundaries, bounded causal filling, registry retention, alert boundaries, ledger restart/replay, cloud-ledger import, drift insufficiency/maturity, simulated LLM failures, and saved inference. Streamlit's AppTest exercised the six dashboard tabs without exceptions. Full historical runs, model fitting, SHAP additivity, and the frozen holdout are separate integration evidence, not synthetic unit tests.

The January-June 2026 evaluation was performed after freezing selections and artifact fingerprints. Do not change models based on that result and describe the same period as untouched again. `agentweather.holdout --download` refuses a second evaluation; `--reproduce` permits the same weights and scoring model code. The original report additionally fingerprinted `forecast.py`, which the evaluator never imports; reproductions compare the model/data code actually used. A later Windows/Linux path-loader fix did not alter model weights or scores.

See [FINAL_REPORT.md](FINAL_REPORT.md) for measured results and [CLOUD_SETUP.md](CLOUD_SETUP.md) for unfinished external setup.
