# AgentWeather

[Open the Faisalabad dashboard](https://agentweather-faisalabad.streamlit.app/) for hourly weather and air-quality forecasts in Pakistan time.

Every hour, AgentWeather forecasts the next 24 hours for Faisalabad. Open the dashboard for the latest outlook, alerts and agent activity. The [final report](docs/FINAL_REPORT.md) covers the data, cleaning, model comparisons and agent performance. The [requirements checklist](docs/REQUIREMENTS.md) links each part of the brief to its implementation and verification.

## Forecast outputs

- US Air Quality Index (US AQI, standard 0-500 scale)
- Temperature (degrees Celsius)
- Precipitation amount and rain probability
- Relative humidity
- UV Index
- Wind speed and direction

## How the forecast works

The training pipeline compares Ridge, SARIMAX and PyTorch LSTM models against the previous day’s value at the same hour for each of the 24 forecast leads. A four-node LangGraph pipeline saves forecasts, alerts, reports and drift checks in a persistent ledger. The Streamlit dashboard includes EDA, agent activity, monitoring and SHAP candidate explanations.

The development archive contains 26,304 hourly records from 2023–2025. A separate January–June 2026 archive was used for evaluation. The operational archive extends through 15 December 2026 with 34,680 hourly records. Daily and drift-triggered training compare each output against the registered model on two later periods. Hopsworks stores the historical tables and selected models. GitHub Actions runs the four agents and publishes a dated 24-hour forecast. The free continuity path uses a private checkpoint of the approved models, observations and agent history. Hourly inference and daily training can operate independently of Hopsworks. A separate reconciliation workflow copies queued records back to the Feature Store and verifies the writes. The public dashboard also includes a historical example for local use.

The live precipitation model is an LSTM. We tried switching to a GFS blend for forecast hours that looked dry. Across two Faisalabad monsoons, no lead met the wet-hour selection rule. [Rain results and decision](docs/FINAL_REPORT.md#rain-model-selection-across-two-monsoons)

![Faisalabad forecast dashboard with the six-hour outlook and air quality timeline](docs/dashboard_preview.png)

- [EDA notebook with plots and explanations](notebooks/01_faisalabad_eda.ipynb)
- [Findings and data decisions](docs/EDA.md)
- [Dataset sources](docs/DATASET.md) and [coverage audit](docs/HISTORICAL_AUDIT.md)
- [Forecasting preparation and baseline results](docs/FORECASTING.md)
- [First trained model and its limitations](docs/CLASSICAL_MODEL.md)
- [Rain-probability diagnosis, improvement, and plots](docs/RAIN_PROBABILITY.md)
- [Run the local system](docs/SYSTEM.md)
- [Cloud setup and schedules](docs/CLOUD_SETUP.md)

## Run the dashboard and agent pipeline

From the repository root, create a Python 3.11 virtual environment with `python -m venv .venv` and download the history with `python scripts/audit_history.py --download`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m agentweather.train --epochs 8
.\.venv\Scripts\python.exe -m agentweather.run
.\.venv\Scripts\python.exe -m agentweather.explain
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Download the documented archive first if it is absent. A dashboard-only checkout can use `requirements.txt` and the committed historical snapshot without model binaries. The public dashboard is linked at the top of this page.

With the trained model artifacts available locally, run a labelled current-data forecast:

```powershell
$env:ALLOW_EXPERIMENTAL_LIVE = 'true'
.\.venv\Scripts\python.exe -m agentweather.run --live --write-check
```

The dashboard reads the saved result and shows its input and target times in Pakistan time. For hourly updates on this computer, run `.\scripts\run_hourly_local.ps1` in a separate PowerShell window and keep it open. Press Ctrl+C to stop it. The dashboard checks for a new saved forecast every minute while the page is open.

## Collect a sample

Requires Python 3.11 or later. No additional packages or API key are needed.

```powershell
python scripts/collect_sample.py --start 2025-01-01 --end 2025-01-07
```

The script saves raw responses, hourly CSV files, and coverage summaries under `data/samples/`. Downloaded data stays out of Git.

## Check the historical dataset

```powershell
python scripts/audit_history.py --download
python -m unittest discover -s tests -p "test_audit_history.py" -v
```

The download resumes from validated monthly files in `data/historical/`. It writes an aligned table to `data/processed/` and audit summaries to `docs/audit_2023_2025/`. Run without `--download` to audit local files without network requests. The audit does not fill gaps or remove outliers. Its exit status reports coverage, not readiness for model training.

## Run the EDA

After downloading the history:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt
python scripts/check_warming_source.py
.\.venv\Scripts\python.exe scripts/eda_faisalabad.py
.\.venv\Scripts\python.exe scripts/build_eda_notebook.py --execute
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The source comparison downloads one day of ERA5-Land data for diagnosis. It does not replace the ERA5 training candidate. Figures and tables are saved under `docs/eda/`. The EDA preserves source values and records unresolved questions rather than deleting unusual weather.

## Prepare the forecasting experiment

```powershell
.\.venv\Scripts\python.exe scripts/prepare_forecasting.py
```

This creates local training, validation, and forecast-only tables under `data/forecasting/`, plus aggregate benchmark results under `docs/forecasting/`. The experiment uses a +24h horizon and assumes issue-hour data is available. Source publication delays and live compatibility still need checking. Since all three historical years were explored, 2025 is development validation. The later frozen evaluation uses January-June 2026; see the implementation report for results and limitations.

## Train the first classical model

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-models.txt
.\.venv\Scripts\python.exe scripts/train_classical.py
```

Fitted models and scalers stay in `models/classical_24h/`. Aggregate results are in `docs/forecasting/`. The script verifies that saved models reproduce their predictions. This is a local experiment, with no automatic promotion or live deployment.

## Check and improve rain probability

```powershell
.\.venv\Scripts\python.exe scripts/improve_rain.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The rain experiment selects candidates using two pre-2025 chronological folds and compares the selected model with the original on 2025 development data. Brier score improves from 0.04620 to 0.04274. False-alarm rates remain substantial at lower probability cutoffs; no public alert threshold is established. The revised local model is saved under `models/rain_improved_24h/`, with reports and plots under `docs/forecasting/rain/`.

Python checks also run on GitHub pushes and pull requests. These checks use synthetic data and do not download the historical archive.
