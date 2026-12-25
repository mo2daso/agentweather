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
- `train.yml`: runs daily at 00:17 UTC, or by manual/drift dispatch. It restores incumbents, reproduces the audited archive, reads matching Feature Store training tables, trains, and uploads accepted selections. This currently repeats the fixed historical experiment; it is not yet validated training on an expanding live dataset.
- `tests.yml`: runs offline checks for pushes and pull requests without cloud secrets.

Under Settings → Secrets and variables → Actions, enter the secrets and variables above. Start with ENABLE_AUTOMATION=false and ALLOW_EXPERIMENTAL_LIVE=true. In Actions, choose each workflow and click Run workflow on main. Check both job logs and the new issue time in Hopsworks. Then set ENABLE_AUTOMATION=true and check the following scheduled run. The hourly workflow has published from a GitHub-hosted runner. Daily and drift-triggered training still need hosted verification. For team notification, enable Issues on the repository and set the Actions variable DRIFT_ASSIGNEE to an assignable GitHub username such as mo2daso. A scheduled drift request dispatches training and opens an assigned issue containing the run link. Verify delivery when a genuine drift request occurs.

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
