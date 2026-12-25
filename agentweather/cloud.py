"""Optional Hopsworks transport. Missing configuration never implies cloud success."""
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from functools import lru_cache

import pandas as pd

from .common import ROOT, configured, now_utc, artifact_path


@lru_cache(maxsize=1)
def _process_certificates():
    # Concurrent dashboard and ingestion processes have independent client lifetimes.
    return tempfile.TemporaryDirectory(prefix="agentweather-hops-")


def project():
    if not configured("HOPSWORKS_API_KEY") or not configured("HOPSWORKS_PROJECT"):
        raise RuntimeError("Hopsworks project/API key are not configured")
    import hopsworks
    options = {"project": os.environ["HOPSWORKS_PROJECT"], "api_key_value": os.environ["HOPSWORKS_API_KEY"]}
    if configured("HOPSWORKS_HOST"):
        options["host"] = os.environ["HOPSWORKS_HOST"]
    options["cert_folder"] = os.getenv("HOPSWORKS_CERT_FOLDER") or _process_certificates().name
    return hopsworks.login(**options)


def upload_table(fs, name, table):
    if table.empty:
        return
    group = fs.get_or_create_feature_group(name="agentweather_"+name, version=1, primary_key=["record_id"],
                                           event_time="event_time", online_enabled=False,
                                           description="AgentWeather experimental data; see repository provenance and availability limits")
    group.insert(table, write_options={"wait_for_job": True})


def write_tables(fs, tables):
    tables = [(name, table) for name, table in tables if not table.empty]
    if not tables:
        return
    if os.getenv("HOPSWORKS_WRITE_ROUTE") != "project_job":
        for i, (name, table) in enumerate(tables):
            try:
                upload_table(fs, name, table)
            except OSError as error:
                if "hdfs" not in str(error).lower():
                    raise
                tables = tables[i:]
                break
        else:
            return
    p = project()
    files = p.get_dataset_api()
    stage = "Resources/agentweather_write_" + uuid.uuid4().hex
    files.mkdir(stage)
    worker = ROOT / "scripts/hopsworks_table_writer.py"
    worker_digest = hashlib.sha256(worker.read_bytes()).hexdigest()[:12]
    with tempfile.TemporaryDirectory() as folder:
        manifest = []
        for name, table in tables:
            file = Path(folder) / (name + ".parquet")
            table.to_parquet(file, index=False)
            files.upload(str(file), stage)
            manifest.append({"name": name, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()})
        index = Path(folder) / "tables.json"
        index.write_text(json.dumps(manifest), encoding="utf-8")
        files.upload(str(index), stage)
        script = Path(folder) / ("agentweather_writer_" + worker_digest + ".py")
        shutil.copyfile(worker, script)
        remote_script = "Resources/" + script.name
        if not files.exists(remote_script):
            files.upload(str(script), "Resources", overwrite=True)
    jobs = p.get_job_api()
    cfg = jobs.get_configuration("PYTHON")
    cfg["appPath"] = "/Projects/" + p.name + "/" + remote_script
    job = jobs.create_job("agentweather_writer_" + worker_digest, cfg)
    execution = job.run(args=stage)
    if not execution.success:
        raise RuntimeError(f"Hopsworks table writer failed in execution {execution.id}; batch retained at {stage}")
    print(f"Hopsworks execution {execution.id} verified {len(tables)} tables.", flush=True)
    try:
        files.remove(stage)
    except Exception as error:
        print(f"Could not clean verified staging folder {stage}: {type(error).__name__}", flush=True)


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


def sync(ledger, observations, features, run_id=None):
    fs = project().get_feature_store()
    source_kind = observations.attrs.get("source_kind", "ERA5_and_CAMS_archive")
    tables = [("raw", frame_table(observations, source_kind=source_kind))]
    # Preserve partial warmup rows: their current inputs are sequence context.
    # Dropping whole rows would change the first eligible LSTM training window.
    tables.append(("features", frame_table(features, source_kind=source_kind)))
    if source_kind == "ERA5_and_CAMS_archive":
        from .data import encoded_observations
        labels = encoded_observations(observations)
        tables.append(("labels", frame_table(labels, source_kind=source_kind)))
    write_tables(fs, tables + list(ledger_tables(ledger, run_id)))


def sync_ledger(fs, ledger, run_id=None):
    write_tables(fs, ledger_tables(ledger, run_id))


def ledger_tables(ledger, run_id):
    """Publish the complete event history at bootstrap, or one completed run."""
    with ledger.connect() as connection:
        if run_id is None:
            events = connection.execute("SELECT id,time,kind,payload FROM events").fetchall()
            states = connection.execute("SELECT run_id,payload FROM states").fetchall()
        else:
            events = connection.execute(
                "SELECT id,time,kind,payload FROM events WHERE json_extract(payload,'$.run_id')=?", (run_id,)
            ).fetchall()
            states = connection.execute("SELECT run_id,payload FROM states WHERE run_id=?", (run_id,)).fetchall()

    rows = []
    for key, time, kind, payload in events:
        event = {"id": key, "time": time, "kind": kind, **json.loads(payload)}
        rows.append({"kind": kind, "record_id": key, "event_time": pd.Timestamp(time).value // 1_000_000,
                     "payload": json.dumps(event, allow_nan=False)})
    if rows:
        table = pd.DataFrame(rows)
        mapping = {"forecast": "forecasts", "llm_call": "agent_calls", "failure": "failures",
                   "drift": "drift", "decision": "decisions"}
        for kind, name in mapping.items():
            yield name, table.loc[table.kind == kind].drop(columns="kind")
        yield "agent_events", table.drop(columns="kind")
    # A visible state points to a run whose event writes have already completed.
    if states:
        yield "states", pd.DataFrame([
            {"record_id": key, "event_time": pd.Timestamp(json.loads(value)["created_at"]).value // 1_000_000,
             "payload": value} for key, value in states
        ])


def restore_ledger(ledger):
    fs = project().get_feature_store()
    # Ten days of live outcome history plus the 24-hour lead and a day of margin.
    since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=12)).value // 1_000_000
    events = fs.get_feature_group("agentweather_agent_events", version=1).read(start_time=since)
    states = fs.get_feature_group("agentweather_states", version=1).read(start_time=since)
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
        if (source / "transport.json").exists():
            transport = json.loads((source / "transport.json").read_text())
            if hashlib.sha256((source / "models.joblib").read_bytes()).hexdigest() == transport["portable_sha256"]:
                continue
        transport = portable_copy(source/"models.joblib", destination/"models.joblib")
        write_json(destination/"transport.json", transport)


def register_models(prepared=None, expected_version=None):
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
        verify_bundle(bundle)
        if expected_version is not None:
            versions = remote.get_models("agentweather_experiment")
            if max(v.version for v in versions) != expected_version:
                raise RuntimeError("Incumbent changed during training; repeat the paired evaluation")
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
    for attempt in range(2):
        with tempfile.TemporaryDirectory() as folder:
            downloaded = Path(latest.download(local_path=folder))
            try:
                verify_bundle(downloaded)
            except (ValueError, FileNotFoundError):
                if attempt == 0:
                    continue
                raise
            if not verify_only:
                shutil.copytree(downloaded, ROOT/"models", dirs_exist_ok=True)
            break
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
    group = fs.get_feature_group("agentweather_states", version=1)
    since = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)).value // 1_000_000
    recent = group.read(start_time=since)
    candidates = [json.loads(value) for value in recent["payload"]]
    if not any(state["mode"] == "experimental_live_model_estimates" for state in candidates):
        candidates = [json.loads(value) for value in group.read()["payload"]]
    if not candidates:
        raise ValueError("The Feature Store has no forecast runs yet")
    def priority(state):
        return (state["mode"] == "experimental_live_model_estimates",
                pd.Timestamp(state["forecasts"][0]["issue_time"]), pd.Timestamp(state["created_at"]))
    state = max(candidates, key=priority)
    state["cloud_status"] = "read_from_feature_store"
    start = pd.Timestamp(state["created_at"]).value // 1_000_000
    table = fs.get_feature_group("agentweather_agent_events", version=1).read(start_time=start)
    records = (json.loads(value) for value in table.sort_values("event_time")["payload"])
    events = [event for event in records if event.get("run_id") == state["run_id"]]
    return {"state": state, "events": events}


DASHBOARD_FOLDER = "Resources/agentweather_dashboard"


def publish_dashboard(snapshot):
    """Publish a small dashboard copy after its Feature Store writes succeed."""
    state = snapshot["state"]
    if state["mode"] != "experimental_live_model_estimates":
        return
    from .presentation import validate_forecast
    validate_forecast(state["forecasts"])
    files = project().get_dataset_api()
    def stamp(value):
        return pd.Timestamp(value).tz_convert("UTC").strftime("%Y%m%dT%H%M%S%fZ")

    issue = stamp(state["forecasts"][0]["issue_time"])
    created = stamp(state["created_at"])
    name = f"agentweather-forecast-{issue}-{created}-{state['run_id']}.json"
    if files.exists("Resources/" + name):
        return
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / name
        path.write_text(json.dumps(snapshot, allow_nan=False), encoding="utf-8")
        files.upload(str(path), "Resources", overwrite=False)


def read_published_dashboard(files, immutable_reader=None):
    """Select the newest immutable issue, including when runs finish out of order."""
    latest_name = ""
    offset = 0
    while True:
        paths = files.list("Resources", offset=offset, limit=1000)
        for path in paths:
            name = Path(path).name
            if name.startswith("agentweather-forecast-") and name.endswith(".json"):
                latest_name = max(latest_name, name)
        if len(paths) < 1000:
            break
        offset += len(paths)
    if latest_name:
        latest = "Resources/" + latest_name
        if immutable_reader is not None:
            return immutable_reader(files, latest)
    else:
        latest = DASHBOARD_FOLDER + "/latest.json"
        if not files.exists(latest):
            return read_dashboard()
    return read_dashboard_file(files, latest)


def read_dashboard_file(files, path):
    with tempfile.TemporaryDirectory() as folder:
        local = files.download(path, local_path=str(Path(folder)/"forecast.json"))
        payload = json.loads(Path(local).read_text(encoding="utf-8"))
    payload["state"]["cloud_status"] = "published_from_feature_store"
    return payload
