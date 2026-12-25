# Deploying AgentWeather

## Verified Hopsworks archive and model upload

On 25 December 2026 the first authenticated backfill completed. The local archive contains 26,304 consecutive Faisalabad hours from 2023 through 2025. Its SHA-256 is ae01bb6466e12b1d7f760633b6b68cb6649884c67a365e3c34c04484550ae95c.

The Windows client connected to the regional project host, but a direct Delta write failed at the HDFS connection. We staged raw inputs, derived features and training labels as three Parquet files in Resources/agentweather_archive_2023_2025. Each staged file was downloaded and its SHA-256 compared with the local file.

The project job agentweather_archive_ingestion (execution 350348) inserted those files into version 1 of agentweather_raw, agentweather_features and agentweather_labels. It read back each group, sorted by record ID and checked every column and value against its staged file, including missing values. All three checks passed with 26,304 rows per group. The three tables represent the same hours. A second read through the local training client matched the audited archive and locally computed features and labels exactly: nine raw fields, 96 features and nine encoded label fields, with the first timestamp at 2023-01-01 00:00 UTC and the last at 2025-12-31 23:00 UTC.

The Model Registry contains agentweather_experiment version 1. A fresh download matched all 10 local files byte for byte, including the selection manifest and the three fitted model files used for the eight forecast outputs. No retraining was needed.

The local deployment environment is .venv-cloud with Hopsworks 5.2.5. Set HOPSWORKS_HOST to the regional hostname shown in the project dashboard, alongside HOPSWORKS_PROJECT and HOPSWORKS_API_KEY in the ignored .env file. Keep the original .venv for training. The [transport check](cloud_transport_check.json) documents why the deployment bundle uses portable reference arrays.

## Before the first hosted forecast

The archive and model bundle are in place. The hourly workflow also expects saved agent state and ledger events before it can restore an earlier run. Seed and verify those groups before turning on the schedule. Configure the regional HOPSWORKS_HOST for the runner and the dashboard. The public dashboard and hosted hourly workflow still require end-to-end checks.

## LLM

Create an API key with the chosen provider if the live LLM requirement is to be exercised. The implemented transport is Groq. Put `GROQ_API_KEY` and a model identifier currently available to that account in the local environment or GitHub secrets/variables. The application makes no LLM requests without both. No model identifier is invented or assumed permanently available. Network failure and invalid-output paths have been tested with simulated responses, not a real provider key.

## GitHub Actions

Repository secrets: `HOPSWORKS_PROJECT`, `HOPSWORKS_API_KEY`, optional `HOPSWORKS_HOST`, and optional `GROQ_API_KEY`.

Repository variables: `GROQ_MODEL`, `ENABLE_AUTOMATION`, and `ALLOW_EXPERIMENTAL_LIVE`.

Both schedules remain disabled unless `ENABLE_AUTOMATION=true`. The hourly workflow also requires `ALLOW_EXPERIMENTAL_LIVE=true`. This is intentional because source compatibility is not production-validated and accounts are not configured.

- `hourly.yml`: runs at minute 11 hourly, restores models/shared state, collects source snapshots, generates forecasts, runs the graph, syncs logs, and dispatches extra training after a non-cooled-down drift request.
- `train.yml`: runs daily at 00:17 UTC, or by manual/drift dispatch. It restores incumbents, reproduces the audited archive, reads matching Feature Store training tables, trains, and uploads accepted selections. This currently repeats the fixed historical experiment; it is not yet validated training on an expanding live dataset.
- `tests.yml`: runs offline checks for pushes and pull requests without cloud secrets.

Under Settings → Secrets and variables → Actions, enter the secrets and variables above. Start with ENABLE_AUTOMATION=false and ALLOW_EXPERIMENTAL_LIVE=true. In Actions, choose each workflow and click Run workflow on main. Check both job logs and the new issue time in Hopsworks. Then set ENABLE_AUTOMATION=true and check the following scheduled run. These workflows have not been executed against an account. For team notification, enable Issues on the repository and set the Actions variable DRIFT_ASSIGNEE to an assignable GitHub username such as mo2daso. A scheduled drift request dispatches training and opens an assigned issue containing the run link. Verify delivery when a genuine drift request occurs.

## Streamlit Community Cloud

The [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) describes connecting the GitHub repository and selecting an entrypoint.

1. Create a Streamlit Community Cloud account and connect GitHub `mo2daso`.
2. Create an app for `mo2daso/agentweather`, branch `main`, entrypoint `streamlit_app.py`, Python 3.11.
3. The root requirements.txt includes the hosted dashboard dependencies.
4. In Advanced settings, add HOPSWORKS_PROJECT and HOPSWORKS_API_KEY as quoted TOML strings, one per line. Add HOPSWORKS_HOST only for a custom host. Use read access for the dashboard.
5. Bootstrap the cloud feature groups before entering secrets. The dashboard surfaces cloud errors and does not disguise an unavailable cloud feed as current data.
6. Open the final URL without signing in, verify every tab, and add the actual URL to README. No public URL exists yet.

The hosted UI reads precomputed results; training runs belong in GitHub Actions, not inside web requests. Hopsworks supplies the shared ledger so the app does not rely on a free host's temporary filesystem for persistence.
