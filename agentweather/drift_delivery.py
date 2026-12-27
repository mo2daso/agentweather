"""GitHub dispatch and assigned issues for real Forecast Ledger requests."""
import json
import os
import re
import subprocess
import sys

import pandas as pd

from .cloud import project


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True).strip()


def request_id():
    value = os.environ["DRIFT_STATE"]
    if not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Invalid Forecast Ledger state ID")
    return value


def dispatch():
    state_id = request_id()
    records = json.loads(gh("run", "list", "--workflow", "train.yml", "--limit", "100",
                            "--json", "displayTitle,status,conclusion"))
    title = "Retrain for drift " + state_id
    if any(r["displayTitle"] == title and (r["status"] != "completed" or r["conclusion"] == "success") for r in records):
        print("This drift request already has a retraining run.")
        return
    gh("workflow", "run", "train.yml", "-f", "request_source=drift", "-f", "drift_state=" + state_id)


def notify():
    state_id = request_id()
    if os.getenv("CONTINUITY_DIR"):
        from .ledger import Ledger
        state = Ledger().state(state_id)
        if state is None:
            raise ValueError("Missing checkpoint for drift request")
    else:
        state = cloud_state(state_id)
    return notify_state(state_id, state)


def cloud_state(state_id):
    fs = project().get_feature_store()
    table = fs.get_feature_group("agentweather_states", version=1).read()
    matches = table.loc[table.record_id == state_id, "payload"]
    if len(matches) != 1:
        raise ValueError("Drift request state missing from Feature Store")
    return json.loads(matches.iloc[0])


def notify_state(state_id, state):
    if state["mode"] != "experimental_live_model_estimates" or not state["request_training"]:
        raise ValueError("State has no live training request")
    signals = [r for r in state["drift"] if r["action"] == "request_training"]
    if not signals:
        raise ValueError("No triggering metric")
    title = "Faisalabad drift review " + state_id[:16]
    owner = os.environ["DRIFT_ASSIGNEE"]
    issues = json.loads(gh("issue", "list", "--state", "all", "--search", title + " in:title",
                           "--json", "number,title,assignees"))
    issue = next((i for i in issues if i["title"] == title), None)
    if issue:
        number = str(issue["number"])
        if owner.lower() not in {a["login"].lower() for a in issue["assignees"]}:
            gh("issue", "edit", number, "--add-assignee", owner)
    else:
        when = pd.Timestamp(state["created_at"]).tz_convert("Asia/Karachi")
        metrics = "\n".join(f"- {r['metric']} ({r['type']} drift): {r['score']:.3g}, threshold {r['threshold']:.3g}" for r in signals)
        url = f"https://github.com/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
        body = f"@{owner}, the Drift Agent requested retraining at {when:%Y-%m-%d %H:%M} PKT.\n\n{metrics}\n\n[Training run and model comparison]({url})\n\nLedger state: `{state_id}`"
        number = gh("issue", "create", "--assignee", owner, "--title", title, "--body", body).rsplit("/", 1)[-1]
    receipt = json.loads(gh("issue", "view", number, "--json", "url,assignees"))
    if owner.lower() not in {a["login"].lower() for a in receipt["assignees"]}:
        raise RuntimeError("GitHub did not confirm issue assignment")
    print("Assigned drift notification:", receipt["url"], flush=True)


if __name__ == "__main__":
    {"dispatch": dispatch, "notify": notify}[sys.argv[1]]()
