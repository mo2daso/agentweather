"""Execute an idempotent four-agent run, locally or against current provider data."""
import argparse
import json
import os
import hashlib
import pandas as pd

from .common import ROOT, load_environment, now_utc, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Fetch current provider estimates; still an experimental source shift")
    parser.add_argument("--sync-cloud", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--restore-cloud-state", action="store_true")
    parser.add_argument("--write-check", action="store_true", help="Save a technical check of a successful current-data run")
    args = parser.parse_args()
    if args.write_check and not args.live:
        parser.error("--write-check requires --live")
    load_environment()
    from .agents import run_graph
    from .data import load_history, features_for
    from .ingest import collect_live
    from .ledger import Ledger
    ledger = Ledger()
    started_at = now_utc()
    write_json(ROOT/"data/dashboard/update_status.json", {"status": "running", "time": started_at, "current_data": args.live})
    try:
        if args.download_models:
            from .cloud import download_models
            download_models()
        if args.restore_cloud_state:
            from .cloud import restore_ledger
            restore_ledger(ledger)
        if args.live:
            if os.getenv("ALLOW_EXPERIMENTAL_LIVE") != "true":
                raise ValueError("Live source compatibility is not validated. Set ALLOW_EXPERIMENTAL_LIVE=true only to run a labelled experiment")
            observations, manifest = collect_live()
            mode = "experimental_live_model_estimates"
            source_id = hashlib.sha256(":".join(item["response_sha256"] for item in manifest).encode()).hexdigest()
        else:
            observations, digest = load_history()
            manifest = {"historical_sha256": digest}
            mode = "retrospective"
            source_id = digest
        state = run_graph(observations, ledger, mode, source_id=source_id)
        from .presentation import validate_forecast
        validate_forecast(state["forecasts"], pd.Timestamp.now(tz="UTC") if args.live else None)
        state["source_manifest"] = manifest
        state["cloud_status"] = "not_synced"
        state["source_id"] = source_id
        if os.getenv("GITHUB_RUN_ID"):
            state["github_run_id"] = os.environ["GITHUB_RUN_ID"]
            state["github_event"] = os.getenv("GITHUB_EVENT_NAME")
            state["forecast_trigger"] = os.getenv("FORECAST_TRIGGER") or state["github_event"]
        ledger.save(state["run_id"], state)
        if args.sync_cloud:
            from .cloud import sync
            features, _ = features_for(observations, fill_hours=2)
            sync(ledger, observations, features, run_id=state["run_id"])
            state["cloud_status"] = "sync_succeeded"
        # Do not mix older historical/demo calls into the current run's panels.
        snapshot = {"state": state, "events": [event for event in ledger.events(limit=5000) if event.get("run_id") == state["run_id"]]}
        if os.getenv("CONTINUITY_DIR") and args.live and not args.sync_cloud:
            from .continuity import save_run
            state["cloud_status"] = "continuity_checkpoint"
            save_run(snapshot, observations)
        if args.sync_cloud and args.live:
            from .cloud import publish_dashboard
            publish_dashboard(snapshot)
        write_json(ROOT / "data/dashboard/latest.json", snapshot)
        if not args.live:
            write_json(ROOT / "dashboard_data/retrospective.json", snapshot)
        write_json(ROOT/"data/dashboard/update_status.json", {"status": "success", "time": now_utc(), "current_data": args.live,
                                                             "run_id": state["run_id"]})
        if args.write_check:
            write_json(ROOT/"docs/current_forecast_check.json", {"checked_at": now_utc(), "run_id": state["run_id"],
                "source_id": source_id, "source_rows": len(observations), "missing_by_field": observations.isna().sum().to_dict(),
                "cutoff": observations.index[-1].isoformat(), "target_start": state["forecasts"][0]["target_time"],
                "target_end": state["forecasts"][-1]["target_time"], "forecast_hours": len(state["forecasts"]),
                "checks": ["validated provider units", "no future-valid-time features", "24 consecutive future targets", "finite bounded predictions", "immutable source snapshots with fingerprints", "four-agent run completed"],
                "sources": manifest, "live_accuracy": "not yet measured; target outcomes must mature first", "cloud": state["cloud_status"]})
        github_output = os.getenv("GITHUB_OUTPUT")
        if github_output:
            with open(github_output, "a", encoding="utf-8") as handle:
                requests = [r for r in ledger.events("training_request") if r.get("mode") == mode]
                if requests and pd.Timestamp.now(tz="UTC") - pd.Timestamp(requests[0]["time"]) < pd.Timedelta(hours=24):
                    print("drift_state=" + requests[0]["run_id"], file=handle)
                handle.write(f"request_training={str(state['request_training']).lower()}\n")
        print(json.dumps({"mode": mode, "forecast_hours": len(state["forecasts"]), "alerts": len(state["alerts"]),
                          "request_training": state["request_training"], "cloud_status": state["cloud_status"]}))
    except Exception as error:
        ledger.log("failure", {"agent": "pipeline", "error": type(error).__name__, "detail": str(error)[:400]})
        write_json(ROOT/"data/dashboard/update_status.json", {"status": "failed", "time": now_utc(), "current_data": args.live,
                                                             "error": type(error).__name__, "detail": str(error)[:400]})
        raise


if __name__ == "__main__":
    main()
