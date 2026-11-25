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
    table["record_id"] = [hashlib.sha256(f"Faisalabad:{timestamp.isoformat()}".encode()).hexdigest() for timestamp in table.index]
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


def register_models():
    registry = json.loads((ROOT / "models/registry/current.json").read_text())
    remote = project().get_model_registry()
    if not any(decision["action"] == "accept" for decision in registry["decisions"]):
        return []
    (ROOT/"tmp").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/"tmp") as temporary:
        bundle = Path(temporary)/"bundle"
        bundle.mkdir()
        (bundle/"registry").mkdir()
        shutil.copy2(ROOT/"models/registry/current.json", bundle/"registry/current.json")
        for relative in {selection["artifact"] for selection in registry["selections"].values()}:
            source = artifact_path(relative)
            destination = bundle/source.relative_to(ROOT/"models")
            shutil.copytree(source, destination)
            from .serialization import portable_copy
            from .common import write_json
            transport = portable_copy(source/"models.joblib", destination/"models.joblib")
            write_json(destination/"transport.json", transport)
        model = remote.python.create_model(name="agentweather_experiment", description="Validation-selected offline bundle; not live-validated", metrics={"horizon_hours": 24})
        model.save(str(bundle))
        return [model.version]


def download_models():
    remote = project().get_model_registry()
    versions = remote.get_models("agentweather_experiment")
    if not versions:
        raise RuntimeError("No experimental model bundle is registered")
    latest = max(versions, key=lambda model: model.version)
    downloaded = Path(latest.download())
    if not (downloaded/"registry/current.json").exists():
        raise ValueError("Downloaded model bundle lacks its selection manifest")
    shutil.copytree(downloaded, ROOT/"models", dirs_exist_ok=True)
    return latest.version


def read_training_tables():
    """Read actual feature-store tables, retaining explicit event timestamps."""
    from scripts import prepare_forecasting as prep
    fs = project().get_feature_store()
    raw = fs.get_feature_group("agentweather_raw", version=1).read()
    features = fs.get_feature_group("agentweather_features", version=1).read()
    for frame in (raw, features):
        frame.index = pd.to_datetime(frame["event_time"], unit="ms", utc=True)
        if frame.index.has_duplicates:
            raise ValueError("Feature Store returned duplicate event timestamps")
        frame.sort_index(inplace=True)
    return raw[prep.FIELDS].astype(float), features.drop(columns=["event_time", "available_at", "record_id", "city", "source_kind"]).astype(float)


def read_dashboard():
    fs = project().get_feature_store()
    states = fs.get_feature_group("agentweather_states", version=1).read()
    latest = states.sort_values("event_time").iloc[-1]
    state = json.loads(latest["payload"])
    state["cloud_status"] = "read_from_feature_store"
    table = fs.get_feature_group("agentweather_agent_events", version=1).read()
    events = [json.loads(value) for value in table.sort_values("event_time").tail(200)["payload"]]
    return {"state": state, "events": events}
