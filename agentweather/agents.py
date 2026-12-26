"""Four LangGraph nodes with persistent decisions, state, forecasts, and failures."""
import hashlib
import json
import os
from typing import TypedDict
from pathlib import Path

import joblib
import pandas as pd
from langgraph.graph import StateGraph, START, END

from .alerts import detect, audience_text, aqi_category, report_summary
from .common import ROOT, now_utc, write_json, artifact_path
from .data import METRICS
from .drift import data_drift, model_drift, seasonal_checks
from .forecast import forecast
from .llm import generate
from .serialization import reference_frame
from .presentation import validate_forecast


class State(TypedDict, total=False):
    run_id: str
    created_at: str
    mode: str
    forecasts: list
    alerts: list
    audience_messages: dict
    report: str
    report_issue_time: str | None
    report_status: str
    drift: list
    request_training: bool
    registry_status: str


def run_graph(observations, ledger, mode="retrospective", source_id=None):
    registry_bytes = (ROOT / "models/registry/current.json").read_bytes()
    wind = json.loads(registry_bytes).get("selections", {}).get("wind_direction_10m", {})
    if wind.get("gfs_weight"):
        from .vintage_wind import reference_for_frame
        reference = reference_for_frame(observations)
        source_id = f"{source_id}:{json.dumps(reference, sort_keys=True)}"
    run_id = hashlib.sha256(f"{mode}:{observations.index[-1].isoformat()}:{source_id or 'legacy'}:".encode()+registry_bytes).hexdigest()
    previous = ledger.state(run_id)
    if previous:
        return previous
    issue_date = str(observations.index[-1].tz_convert("Asia/Karachi").date())

    def decision(agent, action, details=None):
        ledger.log("decision", {"run_id": run_id, "mode": mode, "agent": agent, "action": action, "details": details or {}})

    def previous_events(kind):
        return [event for event in ledger.events(kind, limit=1000) if event.get("mode", "retrospective") == mode]

    context = {}

    def forecast_node(state):
        rows, registry, features, filled = forecast(observations)
        validate_forecast(rows, pd.Timestamp.now(tz="UTC") if mode != "retrospective" else None)
        context.update(registry=registry, features=features)
        records = []
        for row in rows:
            for metric in METRICS:
                selected = registry["selections"][metric]
                family = selected["family"]
                version = selected["artifact"]
                if family.startswith("boost_preserve_"):
                    if row["horizon"] == 24:
                        origin = selected["final_lead_origin"]
                        family, version = origin["family"], origin["artifact"]
                    else:
                        family = "hourly_boost"
                if row["horizon"] < 24 and family in ("ridge_rain_trees", "ridge_rain_logistic", "ridge_wind_flow"):
                    family = "ridge"
                validation_rmse = selected["validation_rmse"]
                fallback = selected.get("daily_repeat_horizons", {})
                if str(row["horizon"]) in fallback:
                    family = "seasonal_naive"
                    validation_rmse = fallback[str(row["horizon"])]
                if selected.get("daily_repeat_weight") and row["horizon"] <= selected.get("daily_repeat_until", 24):
                    family += "_daily_repeat_blend"
                if selected.get("gfs_weight"):
                    if observations.attrs["gfs_wind"]["applied"]:
                        family += "_gfs00_blend"
                    else:
                        validation_rmse = selected["fallback_validation_rmse"]
                event_id = f"{run_id}:{row['horizon']}:{metric}"
                records.append((event_id, {
                    "run_id": run_id, "mode": mode, "issue_time": row["issue_time"],
                    "target_time": row["target_time"], "horizon": row["horizon"],
                    "metric": metric, "prediction": row[metric], "model": family,
                    "model_version": version, "validation_rmse": validation_rmse,
                }))
        ledger.log_forecasts(records)
        decision("Forecast", "saved", {"rows": len(rows), "filled_source_values": filled})
        return {"forecasts": rows, "registry_status": registry["status"]}

    def alert_node(state):
        alerts = detect(state["forecasts"])
        signatures = sorted(alert["id"] for alert in alerts)
        old = previous_events("alerts")
        new = not old or signatures != old[0].get("signatures", [])
        if old and not new:
            def aqi_band(items):
                return next((aqi_category(item["value"]) for item in items if item["metric"] == "us_aqi"), None)
            new = aqi_band(alerts) != aqi_band(old[0].get("alerts", []))
        messages = generate(ledger, "Alert", audience_text(alerts), run_id=run_id)
        ledger.log("alerts", {"run_id": run_id, "mode": mode, "signatures": signatures, "alerts": alerts, "messages": messages, "new_alert": new})
        context["new_alert"] = new
        decision("Alert", "evaluated", {"hazards": len(alerts), "new_alert": new})
        return {"alerts": alerts, "audience_messages": messages}

    def report_node(state):
        reports = previous_events("report")
        if reports and reports[0].get("local_date") == issue_date and not context["new_alert"]:
            decision("Weather Report", "skipped", {"reason": "already_reported_today_and_no_new_alert"})
            return {"report": reports[0]["report"], "report_issue_time": reports[0].get("issue_time"), "report_status": "reused_daily_report"}
        rows = state["forecasts"]
        summary = report_summary(rows, state["alerts"])
        result = generate(ledger, "Weather Report", {"report": summary}, run_id=run_id)["report"]
        ledger.log("report", {"run_id": run_id, "mode": mode, "issue_time": rows[0]["issue_time"], "local_date": issue_date, "report": result})
        decision("Weather Report", "written")
        return {"report": result, "report_issue_time": rows[0]["issue_time"], "report_status": "new_report"}

    def drift_node(state):
        registry, features = context["registry"], context["features"]
        selection = registry["selections"]["temperature_2m"]
        saved = joblib.load(artifact_path(selection["artifact"]) / "models.joblib")
        columns = [column for column in features if column.endswith("_now")]
        reference = reference_frame(saved)
        thresholds = saved.get("drift_thresholds")
        if thresholds is None and "issue_month" in reference:
            calibration = json.loads((Path(__file__).resolve().parents[1] / "docs/model_comparison/seasonal_drift.json").read_text())
            if calibration["artifact"].replace(chr(92), "/") == selection["artifact"].replace(chr(92), "/"):
                thresholds = calibration["thresholds"]
        if thresholds and "issue_month" in reference:
            rows = seasonal_checks(reference, features.tail(168), thresholds)
        else:
            rows = data_drift(reference[columns], features[columns].tail(168))
        reference_obs = observations.loc[:observations.attrs.get("observed_until", observations.index[-1])]
        rows += model_drift(ledger, reference_obs, {m: s["validation_rmse"] for m, s in registry["selections"].items()}, mode=mode)
        requests = any(row["action"] == "request_training" for row in rows)
        previous_requests = previous_events("training_request")
        cooldown = bool(previous_requests and pd.Timestamp.now(tz="UTC")-pd.Timestamp(previous_requests[0]["time"]) < pd.Timedelta(hours=24))
        for row in rows:
            ledger.log("drift", {"run_id": run_id, **row})
        if requests and not cooldown:
            ledger.log("training_request", {"run_id": run_id, "mode": mode, "action": "requested", "external_notification": "pending_workflow_delivery" if os.getenv("GITHUB_ACTIONS") == "true" else "ledger_only"})
        decision("Drift", "cooldown" if cooldown and requests else "training_requested" if requests else "checked",
                 {"events": len(rows), "notification": "logged_for_team_dashboard"})
        return {"drift": rows, "request_training": requests and not cooldown}

    graph = StateGraph(State)
    for name, node in [("forecast", forecast_node), ("alert", alert_node), ("weather_report", report_node), ("drift", drift_node)]:
        def guarded(state, function=node, agent=name):
            try:
                return function(state)
            except Exception as error:
                ledger.log("failure", {"run_id": run_id, "agent": agent, "error": type(error).__name__, "detail": str(error)[:400]})
                raise
        graph.add_node(name, guarded)
    graph.add_edge(START, "forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "weather_report")
    graph.add_edge("weather_report", "drift")
    graph.add_edge("drift", END)
    state = graph.compile().invoke({"run_id": run_id, "created_at": now_utc(), "mode": mode})
    if wind.get("gfs_weight"):
        state["gfs_wind"] = observations.attrs["gfs_wind"]
    ledger.save(run_id, state)
    return state
