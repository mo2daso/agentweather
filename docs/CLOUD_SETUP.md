# Deploying AgentWeather

No Hopsworks or Streamlit account has been connected. The local app and historical demonstration run work, but the project is not yet a deployed serverless submission. Do not report a dashboard URL until it has actually been deployed and opened publicly.

## Hopsworks

Hopsworks currently lists a [free plan](https://www.hopsworks.ai/pricing) with one project, Feature Store, and Model Registry, without a credit card. Create that free project and confirm its client/server version before choosing an SDK. The prepared dependency file targets Hopsworks 5.2; its dependency plan has been checked, but no authenticated upload/download has been performed.

Use a separate environment because the Hopsworks client selects pandas 2.3 and PyArrow below 26, while the original local training environment uses pandas 3.1. The cloud runtime pins scikit-learn 1.7.2 to load the fitted estimators. The experiment report records the other training versions.

Cloud upload repacks reference tables as numeric arrays plus names, without changing fitted estimators or overwriting original artifacts. An isolated pandas 2.3.3 check matched all four candidate inference paths exactly against pandas 3.1.1; [transport evidence](cloud_transport_check.json) records this. The authenticated service itself remains untested.

```powershell
py -3.11 -m venv .venv-cloud
.\.venv-cloud\Scripts\python.exe -m pip install -r requirements-cloud.txt
.\.venv-cloud\Scripts\python.exe -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Edit `.env` locally with `HOPSWORKS_PROJECT`, `HOPSWORKS_API_KEY`, and, if needed, `HOPSWORKS_HOST`. The file is ignored. Keep keys out of chat and commits. Use a key with the permissions needed for the project Feature Store and Model Registry.

After training and a local graph run:

```powershell
.\.venv\Scripts\python.exe -m agentweather.sync --export-bundle tmp/deployment-bundle
.\.venv-cloud\Scripts\python.exe -m agentweather.sync --register-models --prepared-bundle tmp/deployment-bundle
.\.venv-cloud\Scripts\python.exe -m agentweather.sync --verify-download
```

Export once in the training environment. If tmp/deployment-bundle already exists from the local acceptance check, use that verified directory. The registration command backfills the documented raw data, historical feature rows (including unknown warmup values), typed event times and provenance, forecast/log feature groups, and saved shared state. Warmup rows retain current measurements for sequence context; incomplete examples still cannot enter training. The agentweather_labels group stores the archived outcomes by valid time. Training reads those labels and aligns them with each of the 24 forecast horizons. It registers a bundle of the current per-output selections when validation accepted an improvement. The final command downloads the newest registered bundle and verifies the manifest and model checksums without replacing the original local models. Local comparisons preserve incumbents; remote registration does not re-evaluate on the final holdout.

Read back groups and verify row counts, timestamps, schemas, source kinds, and model downloads in the actual account. For training from the Feature Store:

```powershell
.\.venv-cloud\Scripts\python.exe -m agentweather.train --feature-store
```

This reads remote raw/features, verifies that their documented historical slice matches the audited experiment, and trains from those remote tables. It does not silently mix new forecast-API estimates into the ERA5 training source. A validated rolling/live training dataset is still needed before claiming adaptive production retraining.

Live runs can restore state and matured forecasts from the Feature Store:

```powershell
# Only after accepting the labelled experimental source shift:
$env:ALLOW_EXPERIMENTAL_LIVE = 'true'
.\.venv-cloud\Scripts\python.exe -m agentweather.run --live --download-models --restore-cloud-state --sync-cloud
```

Bootstrap the historical run and cloud sync first, because a new account does not yet contain state or registered models. A cloud connection/schema error is surfaced; there is no silent claim of upload success.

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
