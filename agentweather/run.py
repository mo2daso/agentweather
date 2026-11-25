"""Execute an idempotent four-agent run, locally or against current provider data."""
import argparse
import json
import os

from .common import ROOT, load_environment, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Fetch current provider estimates; still an experimental source shift")
    parser.add_argument("--sync-cloud", action="store_true")
    parser.add_argument("--download-models", action="store_true")
    parser.add_argument("--restore-cloud-state", action="store_true")
    args = parser.parse_args()
    load_environment()
    from .agents import run_graph
    from .data import load_history, features_for
    from .ingest import collect_live
    from .ledger import Ledger
    ledger = Ledger()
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
        else:
            observations, digest = load_history()
            manifest = {"historical_sha256": digest}
            mode = "retrospective"
        state = run_graph(observations, ledger, mode)
        state["source_manifest"] = manifest
        state["cloud_status"] = "not_synced"
        ledger.save(state["run_id"], state)
        if args.sync_cloud:
            from .cloud import sync
            features, _ = features_for(observations, fill_hours=2)
            sync(ledger, observations, features)
            state["cloud_status"] = "sync_succeeded"
        snapshot = {"state": state, "events": ledger.events(limit=200)}
        write_json(ROOT / "data/dashboard/latest.json", snapshot)
        if not args.live:
            write_json(ROOT / "dashboard_data/retrospective.json", snapshot)
        github_output = os.getenv("GITHUB_OUTPUT")
        if github_output:
            with open(github_output, "a", encoding="utf-8") as handle:
                handle.write(f"request_training={str(state['request_training']).lower()}\n")
        print(json.dumps({"mode": mode, "forecast_hours": len(state["forecasts"]), "alerts": len(state["alerts"]),
                          "request_training": state["request_training"], "cloud_status": state["cloud_status"]}))
    except Exception as error:
        ledger.log("failure", {"agent": "pipeline", "error": type(error).__name__, "detail": str(error)[:400]})
        raise


if __name__ == "__main__":
    main()
