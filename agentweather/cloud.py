"""Optional Hopsworks transport. Missing configuration never implies cloud success."""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from .common import ROOT, configured, now_utc, artifact_path


def project():
    if not configured("HOPSWORKS_API_KEY") or not configured("HOPSWORKS_PROJECT"):
        raise RuntimeError("Hopsworks project/API key are not configured")
    import hopsworks
    options = {"project": os.environ["HOPSWORKS_PROJECT"], "api_key_value": os.environ["HOPSWORKS_API_KEY"]}
    if configured("HOPSWORKS_HOST"):
        options["host"] = os.environ["HOPSWORKS_HOST"]
    return hopsworks.login(**options)


def upload_table(fs, name, table):
    if table.empty:
        return
    group = fs.get_or_create_feature_group(name="agentweather_"+name, version=1, primary_key=["record_id"],
                                           event_time="event_time", online_enabled=False,
                                           description="AgentWeather experimental data; see repository provenance and availability limits")
    group.insert(table, write_options={"wait_for_job": True})


def frame_table(frame, available_at=None, source_kind="ERA5_and_CAMS_archive"):
    table = frame.copy()
    # Explicit Timestamp.value avoids pandas datetime storage-unit assumptions.
    table["event_time"] = [int(timestamp.value // 1_000_000) for timestamp in table.index]
    table["available_at"] = int(pd.Timestamp(available_at or now_utc()).value // 1_000_000)
    namespace = "Faisalabad" if source_kind == "ERA5_and_CAMS_archive" else f"Faisalabad:{source_kind}"
    table["record_id"] = [hashlib.sha256(f"{namespace}:{timestamp.isoformat()}".encode()).hexdigest() for timestamp in table.index]
    table["city"] = "Faisalabad"
    table["source_kind"] = source_kind
    return table.reset_index(drop=True)


def sync(ledger, observations, features):
    fs = project().get_feature_store()
    source_kind = observations.attrs.get("source_kind", "ERA5_and_CAMS_archive")
    upload_table(fs, "raw", frame_table(observations, source_kind=source_kind))
    # Preserve partial warmup rows: their current inputs are sequence context.
    # Dropping whole rows would change the first eligible LSTM training window.
    upload_table(fs, "features", frame_table(features, source_kind=source_kind))
    if source_kind == "ERA5_and_CAMS_archive":
        from .data import encoded_observations
        labels = encoded_observations(observations)
        upload_table(fs, "labels", frame_table(labels, source_kind=source_kind))
    mapping = {"forecast": "forecasts", "llm_call": "agent_calls", "failure": "failures", "drift": "drift", "decision": "decisions"}
    for kind, name in mapping.items():
        records = ledger.events(kind, limit=100000)
        if records:
            table = pd.DataFrame([{"record_id": event["id"], "event_time": int(pd.Timestamp(event["time"]).value//1_000_000),
                                   "payload": json.dumps(event, allow_nan=False)} for event in records])
            upload_table(fs, name, table)
    # Persist shared graph state as part of the Forecast Ledger feature group.
    with ledger.connect() as connection:
        states = connection.execute("SELECT run_id,payload FROM states").fetchall()
    if states:
        upload_table(fs, "states", pd.DataFrame([{"record_id": key, "event_time": int(pd.Timestamp(json.loads(value)["created_at"]).value//1_000_000), "payload": value} for key, value in states]))
    events = ledger.events(limit=20000)
    if events:
        upload_table(fs, "agent_events", pd.DataFrame([{"record_id": event["id"], "event_time": int(pd.Timestamp(event["time"]).value//1_000_000),
                                                       "payload": json.dumps(event, allow_nan=False)} for event in events]))


def restore_ledger(ledger):
    fs = project().get_feature_store()
    events = fs.get_feature_group("agentweather_agent_events", version=1).read().sort_values("event_time").tail(20000)
    states = fs.get_feature_group("agentweather_states", version=1).read().sort_values("event_time").tail(100)
    ledger.restore([json.loads(payload) for payload in events["payload"]], list(zip(states["record_id"], states["payload"])))


def export_bundle(bundle):
    """Package original weights using the environment that trained them."""
    from .serialization import portable_copy
    from .common import write_json
    manifest = ROOT / "models/registry/current.json"
    registry = json.loads(manifest.read_text())
    bundle = Path(bundle)
    bundle.mkdir(parents=True, exist_ok=False)
    (bundle/"registry").mkdir()
    shutil.copy2(manifest, bundle/"registry/current.json")
    for relative in {selection["artifact"] for selection in registry["selections"].values()}:
        source = artifact_path(relative)
        destination = bundle/source.relative_to(ROOT/"models")
        shutil.copytree(source, destination)
        transport = portable_copy(source/"models.joblib", destination/"models.joblib")
        write_json(destination/"transport.json", transport)


def register_models(prepared=None):
    manifest = ROOT / "models/registry/current.json"
    registry = json.loads(manifest.read_text())
    if not any(decision["action"] == "accept" for decision in registry["decisions"]) and not prepared:
        return []
    remote = project().get_model_registry()
    (ROOT/"tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as temporary:
        if prepared:
            bundle = Path(prepared)
            if (bundle/"registry/current.json").read_bytes() != manifest.read_bytes():
                raise ValueError("Prepared bundle differs from the current registry")
            verify_bundle(bundle)
        else:
            bundle = Path(temporary)/"bundle"
            export_bundle(bundle)
        model = remote.python.create_model(name="agentweather_experiment", description="Validation-selected offline bundle", metrics={"horizon_hours": 24})
        model.save(str(bundle))
        return [model.version]


def verify_bundle(downloaded):
    if not (downloaded/"registry/current.json").exists():
        raise ValueError("Downloaded model bundle lacks its selection manifest")
    registry = json.loads((downloaded/"registry/current.json").read_text())
    from .data import METRICS
    if set(registry["selections"]) != set(METRICS):
        raise ValueError("Downloaded registry has incomplete metric selections")
    for relative in {entry["artifact"] for entry in registry["selections"].values()}:
        folder = downloaded / artifact_path(relative).relative_to(ROOT/"models")
        expected = json.loads((folder/"transport.json").read_text())["portable_sha256"]
        if hashlib.sha256((folder/"models.joblib").read_bytes()).hexdigest() != expected:
            raise ValueError("Downloaded model checksum differs from registered transport")


def download_models(verify_only=False):
    remote = project().get_model_registry()
    versions = remote.get_models("agentweather_experiment")
    if not versions:
        raise RuntimeError("No experimental model bundle is registered")
    latest = max(versions, key=lambda model: model.version)
    downloaded = Path(latest.download())
    verify_bundle(downloaded)
    if not verify_only:
        shutil.copytree(downloaded, ROOT/"models", dirs_exist_ok=True)
    return latest.version


def read_training_tables():
    """Read actual feature-store tables, retaining explicit event timestamps."""
    from scripts import prepare_forecasting as prep
    fs = project().get_feature_store()
    raw = fs.get_feature_group("agentweather_raw", version=1).read()
    features = fs.get_feature_group("agentweather_features", version=1).read()
    labels = fs.get_feature_group("agentweather_labels", version=1).read()
    raw = raw.loc[raw["source_kind"] == "ERA5_and_CAMS_archive"].copy()
    features = features.loc[features["source_kind"] == "ERA5_and_CAMS_archive"].copy()
    labels = labels.loc[labels["source_kind"] == "ERA5_and_CAMS_archive"].copy()
    for frame in (raw, features, labels):
        frame.index = pd.to_datetime(frame["event_time"], unit="ms", utc=True)
        if frame.index.has_duplicates:
            raise ValueError("Feature Store returned duplicate event timestamps")
        frame.sort_index(inplace=True)
    metadata = ["event_time", "available_at", "record_id", "city", "source_kind"]
    return raw[prep.FIELDS].astype(float), features.drop(columns=metadata).astype(float), labels.drop(columns=metadata).astype(float)


def read_dashboard():
    fs = project().get_feature_store()
    states = fs.get_feature_group("agentweather_states", version=1).read()
    if states.empty:
        raise ValueError("The Feature Store has no forecast runs yet")
    def priority(state):
        return (state["mode"] == "experimental_live_model_estimates",
                pd.Timestamp(state["forecasts"][0]["issue_time"]), pd.Timestamp(state["created_at"]))
    state = max((json.loads(value) for value in states["payload"]), key=priority)
    state["cloud_status"] = "read_from_feature_store"
    table = fs.get_feature_group("agentweather_agent_events", version=1).read()
    records = (json.loads(value) for value in table.sort_values("event_time")["payload"])
    events = [event for event in records if event.get("run_id") == state["run_id"]]
    return {"state": state, "events": events}
