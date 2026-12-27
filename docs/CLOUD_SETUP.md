# Deploying AgentWeather

## Verified Hopsworks archive and model upload

On 25 December 2026 the first authenticated backfill completed. The local archive contains 26,304 consecutive Faisalabad hours from 2023 through 2025. Its SHA-256 is ae01bb6466e12b1d7f760633b6b68cb6649884c67a365e3c34c04484550ae95c.

The Windows client connected to the regional project host, but a direct Delta write failed at the HDFS connection. We staged raw inputs, derived features and training labels as three Parquet files in Resources/agentweather_archive_2023_2025. Each staged file was downloaded and its SHA-256 compared with the local file.

The project job agentweather_archive_ingestion (execution 350348) inserted those files into version 1 of agentweather_raw, agentweather_features and agentweather_labels. It read back each group, sorted by record ID and checked every column and value against its staged file, including missing values. All three checks passed with 26,304 rows per group. The three tables represent the same hours. A second read through the local training client matched the audited archive and locally computed features and labels exactly: nine raw fields, 96 features and nine encoded label fields, with the first timestamp at 2023-01-01 00:00 UTC and the last at 2025-12-31 23:00 UTC.

The Model Registry contains agentweather_experiment version 1. A fresh download matched all 10 local files byte for byte, including the selection manifest and the three fitted model files used for the eight forecast outputs. No retraining was needed.

The local deployment environment is .venv-cloud with Hopsworks 5.2.5. Set HOPSWORKS_HOST to the regional hostname shown in the project dashboard, alongside HOPSWORKS_PROJECT and HOPSWORKS_API_KEY in the ignored .env file. Keep the original .venv for training. The [transport check](cloud_transport_check.json) documents why the deployment bundle uses portable reference arrays.

## First manual hourly forecast

Execution 350364 seeded seven states, 1,344 forecast records and 1,527 total agent events. An empty local ledger restored all 1,527 events from Hopsworks. We downloaded and verified registry version 1, collected the latest Faisalabad inputs, then executed the four-agent graph on this computer. Hopsworks job 350375 published the new inputs, state and logs and compared the uploaded rows with the submitted rows. Independent dashboard readback matched the run, all 24 hourly forecasts and all 216 event IDs. See the [run record](hopsworks_hourly_check.json).

The forecast covered 25 December at 17:00 through 26 December at 16:00 Pakistan time. Alert recorded two hazard types. The daily report was retained for the same local date and unchanged hazard signatures. Drift recorded 18 checks and respected the existing retraining cooldown. Groq was unconfigured.

The hourly publisher writes a small JSON copy under Resources using the forecast issue time, creation time and run ID in its filename after the Feature Store writes finish. The dashboard reads that copy for interactive use. We downloaded the published view and matched all forecast rows and events with the verified ledger. The web app needs project file read access as well as Feature Store read access.

The forecast cutoff comes from the clock at ingestion. Every successful hourly run publishes another 24-hour window. For unattended operation, configure the GitHub Actions runner below, verify a manual dispatch there, and confirm the first scheduled run advances the issue hour while the local computer is off. Public Streamlit hosting is a separate step.

## LLM

Create an API key with the chosen provider if the live LLM requirement is to be exercised. The implemented transport is Groq. Put `GROQ_API_KEY` and a model identifier currently available to that account in the local environment or GitHub secrets/variables. The application makes no LLM requests without both. No model identifier is invented or assumed permanently available. Run the manual **Check hosted weather text generation** workflow after changing the model. It checks both text agents against the latest published forecast using a separate test ledger. The 25 December verification passed with `openai/gpt-oss-120b`.

## GitHub Actions

Repository secrets: `HOPSWORKS_PROJECT`, `HOPSWORKS_API_KEY`, `HOPSWORKS_HOST` (use eu-west.cloud.hopsworks.ai for this project), and optional `GROQ_API_KEY`.

Repository variables include `GROQ_MODEL`, `ENABLE_AUTOMATION`, `ENABLE_HOURLY_FORECAST`, and `ALLOW_EXPERIMENTAL_LIVE`.

To enable only the hourly forecast, use `ENABLE_HOURLY_FORECAST=true` with `ALLOW_EXPERIMENTAL_LIVE=true`. Keep `ENABLE_AUTOMATION=false` until daily and drift-triggered training are ready. The hourly workflow also requires `ALLOW_EXPERIMENTAL_LIVE=true`. Live inputs come from a different provider product than the historical training inputs.

- `hourly.yml`: requests runs at minutes 11 and 53 each hour. A scheduled run skips forecasting if an earlier run started in the same UTC hour and passed dashboard verification. Otherwise it restores models/shared state, collects source snapshots, generates forecasts, runs the graph, syncs logs, and dispatches extra training after a non-cooled-down drift request.
- `train.yml` runs daily at 00:17 UTC (05:17 PKT) and accepts drift requests. Hourly jobs check for missed daily training after 06:17 PKT. Training reads the expanding archive, compares each candidate with the loaded registry selection and publishes only qualifying changes.
- `tests.yml`: runs offline checks for pushes and pull requests without cloud secrets.

The deployed repository has ENABLE_AUTOMATION=true, ENABLE_HOURLY_FORECAST=true, ALLOW_EXPERIMENTAL_LIVE=true and DRIFT_ASSIGNEE=mo2daso. Set these under Settings → Secrets and variables → Actions → Variables. Keep credentials under Secrets. The assigned GitHub issue links to the drift review. The cloud writer stages each batch, verifies checksums and runs the write inside Hopsworks before reading back the rows.

### Independent hourly timer

The Hopsworks Python job uses [hopsworks_hourly_backup.py](../scripts/hopsworks_hourly_backup.py) at minute 35 UTC each hour. In the Faisalabad project, schedule 27651 is enabled. The job checks GitHub for a running forecast or a successful dashboard verification in the current hour. If both are missing, it dispatches the existing hourly workflow on main. GitHub records these events as `workflow_dispatch`; the forecast state also records `forecast_trigger=hopsworks_timer`. Native GitHub runs record `schedule`. Both timers respect the hourly forecast switch and share the concurrency group.

Store a fine-grained GitHub token in the Hopsworks job owner's personal secret named `AGENTWEATHER_GITHUB_DISPATCH`. Restrict it to mo2daso/agentweather with Actions read/write and an expiry covering the evaluation period. The [hosted check](REQUIREMENTS.md#hosted-forecast-check-on-25-december-2026) records the execution and independently verified dashboard publication.

## Streamlit Community Cloud

The [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) describes connecting the GitHub repository and selecting an entrypoint.

1. Create a Streamlit Community Cloud account and connect GitHub `mo2daso`.
2. Create an app for `mo2daso/agentweather`, branch `main`, entrypoint `streamlit_app.py`, Python 3.11.
3. The root requirements.txt includes the hosted dashboard dependencies.
4. In Advanced settings, add HOPSWORKS_PROJECT and HOPSWORKS_API_KEY as quoted TOML strings, one per line. Set HOPSWORKS_HOST to eu-west.cloud.hopsworks.ai for this project. Use read access for the dashboard.
5. Bootstrap the cloud feature groups before entering secrets. The dashboard surfaces cloud errors and does not disguise an unavailable cloud feed as current data.
6. Open the final URL without signing in, verify every tab, and add the actual URL to README. The deployed app is [AgentWeather Faisalabad](https://agentweather-faisalabad.streamlit.app/).

The hosted UI reads precomputed results; training runs belong in GitHub Actions, not inside web requests. Hopsworks supplies the shared ledger so the app does not rely on a free host's temporary filesystem for persistence.

## Free continuity mode

With `CONTINUITY_MODE=true`, GitHub runs the hourly forecast and daily training with empty Hopsworks credentials. A repository-scoped SSH deploy key in `CONTINUITY_DEPLOY_KEY` grants the workflows access to the private checkpoints.

Each hourly run restores model weights and agent history, fetches current Faisalabad inputs, and validates all 24 leads. It saves observations and events privately before publishing dashboard fields to the public `forecast-feed` branch. The existing Streamlit app checks this feed every minute and dates each issue. Set `AGENTWEATHER_PUBLIC_FEED=true` in the environment for a deployment without Hopsworks secrets.

Daily training extends the private archive and applies the same two-period model comparison as the Hopsworks path. The separate reconciliation workflow writes queued observations, features and agent records by their stable identifiers, verifies the table readback and reconciles the registry. Pending runs stay in private storage during a Hopsworks outage. After recovery, the daily reconciliation retries automatically. Run **Reconcile private checkpoints to Hopsworks** in GitHub Actions for an immediate retry.

Before switching continuity mode off, verify the latest reconciliation, forecast and model registry. The independent timer and GitHub schedules continue through a full Hopsworks outage. The previous Hopsworks hourly timer is paused to conserve the free compute allowance. If the overnight reconciliation never starts, the hourly workflow requests it after 04:00 UTC.

## Independent hourly timer

A cron-job.org job can call the hourly GitHub workflow directly. Generate a cron-job.org API key under account Settings. Create a dedicated fine-grained GitHub token for `mo2daso/agentweather` with Actions read/write permission and an expiry after the intended service period. Save the two credentials in the local ignored `.env` as `CRONJOB_API_KEY` and `CRONJOB_GITHUB_TOKEN`.

Run `python scripts/configure_forecast_timer.py` to configure or update the same job at minute 07 each hour. This stores the dedicated GitHub dispatch token in the timer's HTTPS request header. The cron-job.org account receives no model, training archive, Hopsworks key or private-repository deploy key. GitHub checks whether the hour already has a verified forecast before running inference. After changing or rotating the dispatch token, run the same command again.

Check both the timer's HTTP execution history and the GitHub workflow's forecast verification step. A successful dispatch only confirms GitHub accepted the request.
