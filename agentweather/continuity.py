"""Durable, repository-backed checkpoints for runs without Hopsworks compute."""
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd

from .common import ROOT, write_json
from .data import encoded_observations, features_for
from .ledger import Ledger


def store():
    return Path(os.environ["CONTINUITY_DIR"]).resolve()


def archive_raw():
    from scripts.prepare_forecasting import FIELDS
    return pd.read_parquet(store() / "archive.parquet")[FIELDS]


def training_tables():
    raw = archive_raw()
    return raw, features_for(raw)[0], encoded_observations(raw)


def restore():
    from .cloud import verify_bundle
    source = store() / "models"
    verify_bundle(source)
    shutil.copytree(source, ROOT / "models", dirs_exist_ok=True)
    ledger = Ledger()
    seed = Ledger(store() / "seed.sqlite")
    with seed.connect() as conn:
        states = conn.execute("SELECT run_id,payload FROM states").fetchall()
    ledger.restore(seed.events(limit=1000000), states)
    for path in sorted(store().glob("runs/*/snapshot.json")):
        snapshot = json.loads(path.read_text())
        state = snapshot["state"]
        ledger.restore(snapshot["events"], [(state["run_id"], json.dumps(state))])


def save_run(snapshot, observations):
    from .presentation import validate_forecast
    state = snapshot["state"]
    validate_forecast(state["forecasts"], pd.Timestamp.now(tz="UTC"))
    events = snapshot["events"]
    agents = {e["agent"] for e in events if e["kind"] == "decision"}
    if agents != {"Forecast", "Alert", "Weather Report", "Drift"} or sum(e["kind"] == "forecast" for e in events) != 192:
        raise ValueError("Incomplete forecast checkpoint")
    folder = store() / "runs" / state["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    observations = observations.copy()
    observations.attrs = {"source_kind": observations.attrs["source_kind"]}
    observations.to_parquet(folder / "observations.parquet")
    write_json(folder / "snapshot.json", snapshot)
    public = {"state": {k:v for k,v in state.items() if k in (
        "run_id", "mode", "created_at", "forecasts", "alerts", "audience_messages", "report",
        "report_issue_time", "report_status", "drift", "cloud_status", "github_run_id", "github_event", "registry_status", "forecast_trigger")},
        "events": [{k:v for k,v in e.items() if k in ("kind","agent","action","time","status","latency_ms","error")}
                   for e in events if e["kind"] in ("decision","failure","llm_call")]}
    public["state"]["source_manifest"] = [
        {k:v for k,v in source.items() if k in ("source", "kind", "retrieved_at", "reused_capture", "response_sha256", "conditions")}
        for source in state.get("source_manifest", []) if isinstance(source, dict)
    ]
    write_json(ROOT / "data/dashboard/public.json", public)


def commit(directory, message):
    def git(*args, check=True):
        return subprocess.run(["git","-C",str(directory),*args], check=check)
    git("config","user.name","AgentWeather")
    git("config","user.email","41898282+github-actions[bot]@users.noreply.github.com")
    git("add","-A")
    if git("diff","--cached","--quiet",check=False).returncode == 0:
        return
    git("commit","-qm",message)
    for attempt in range(4):
        if git("push","origin","HEAD:main",check=False).returncode == 0:
            return
        git("pull","--rebase","origin","main")
        time.sleep(2**attempt)
    raise RuntimeError("Checkpoint push failed")


def save_models():
    from .cloud import export_bundle, verify_bundle
    from tempfile import TemporaryDirectory
    report = json.loads((ROOT / "logs/training-comparison.json").read_text())
    if any(d["action"] == "accept" for d in report["decisions"]):
        with TemporaryDirectory() as temporary:
            bundle = Path(temporary) / "models"
            export_bundle(bundle)
            verify_bundle(bundle)
            shutil.copytree(bundle, store() / "models", dirs_exist_ok=True)
    write_json(store() / "training" / (os.environ["GITHUB_RUN_ID"] + ".json"), report)


def model_identity(directory):
    """Compare actual selections and portable weight hashes across platforms."""
    registry = json.loads((directory / "registry/current.json").read_bytes())
    weights = {}
    for entry in registry["selections"].values():
        relative = Path(entry["artifact"].replace(chr(92), "/")).relative_to("models")
        transport = json.loads((directory / relative / "transport.json").read_bytes())
        weights[relative.as_posix()] = transport["portable_sha256"]
    identity = {"selections":registry["selections"], "weights":weights}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def reconcile_registry():
    from tempfile import TemporaryDirectory
    from .cloud import export_bundle, project, register_models, verify_bundle
    models = store() / "models"
    verify_bundle(models)
    identity = model_identity(models)
    receipt_path = store() / "registry-verified.json"
    receipt = json.loads(receipt_path.read_bytes()) if receipt_path.exists() else {}
    registry = project().get_model_registry()
    remote = max(registry.get_models("agentweather_experiment"), key=lambda m:m.version)
    if receipt == {"identity":identity, "version":remote.version}:
        return remote.version
    with TemporaryDirectory() as tmp:
        live = Path(remote.download(local_path=tmp))
        verify_bundle(live)
        version = remote.version
        if model_identity(live) != identity:
            before = int((store() / "registry-version.txt").read_text())
            if version != before:
                raise RuntimeError("Cloud incumbent changed independently. Re-evaluate before promotion.")
            selected = json.loads((models / "registry/current.json").read_bytes())
            decisions = selected.get("decisions", [])
            has_evidence = any(json.loads(path.read_bytes()) == selected for path in store().glob("training/*.json"))
            if not has_evidence or not any(d["action"] == "accept" for d in decisions):
                raise RuntimeError("Model replacement requires a matching accepted training comparison")
            shutil.copytree(models, ROOT / "models", dirs_exist_ok=True)
            bundle = Path(tmp) / "promotion"
            export_bundle(bundle)
            version, = register_models(prepared=bundle, expected_version=before)
            registered = registry.get_model("agentweather_experiment", version=version)
            with TemporaryDirectory() as check:
                downloaded = Path(registered.download(local_path=check))
                verify_bundle(downloaded)
                if model_identity(downloaded) != identity:
                    raise RuntimeError("Registered models differ from the verified checkpoint")
    (store() / "registry-version.txt").write_text(str(version))
    write_json(receipt_path, {"version":version, "identity":identity})
    return version


def reconcile():
    from .cloud import project, frame_table, ledger_tables, publish_dashboard, write_tables
    from .training_archive import extend_archive
    fs = project().get_feature_store()
    def pending(path):
        return not (store() / "synced" / path.parent.name).exists()
    snapshots = [json.loads(path.read_text()) for path in store().glob("runs/*/snapshot.json") if pending(path)]
    snapshots.sort(key=lambda s:s["state"]["created_at"])
    grouped = {}
    ledger = Ledger()
    for snapshot in snapshots:
        state = snapshot["state"]
        key = state["run_id"]
        ledger.restore(snapshot["events"], [(key,json.dumps(state))])
        raw = pd.read_parquet(store() / "runs" / key / "observations.parquet")
        source = raw.attrs["source_kind"]
        for name, frame in (("raw", raw), ("features", features_for(raw,fill_hours=2)[0])):
            grouped.setdefault(name,[]).append(frame_table(frame,state["created_at"],source))
        for name, frame in ledger_tables(ledger,key):
            grouped.setdefault(name,[]).append(frame)
    if grouped:
        write_tables(fs,[(name,pd.concat(frames).drop_duplicates("record_id",keep="last")) for name,frames in grouped.items()])
        publish_dashboard(snapshots[-1])
        for snapshot in snapshots:
            write_json(store() / "synced" / snapshot["state"]["run_id"], {"run":os.environ["GITHUB_RUN_ID"]})
    from .cloud import read_training_tables
    archive = pd.read_parquet(store() / "archive.parquet")
    tables = read_training_tables()
    extend_archive(tables, archive[tables[0].columns], cloud_only=True)
    version = reconcile_registry()
    print(f"Reconciled {len(snapshots)} forecast windows; registry version {version}",flush=True)


if __name__ == "__main__":
    import sys
    commands = {"restore":restore,"save-models":save_models,"sync":reconcile,
                "commit":lambda:commit(store(),"Save AgentWeather checkpoint")}
    commands[sys.argv[1]]()
