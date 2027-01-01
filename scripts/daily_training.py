"""Recover a late daily training run from the hourly workflow without duplicate fits."""
from datetime import datetime, timedelta, timezone
import json
import os
import subprocess
import sys


def api(path, **params):
    cmd = ["gh", "api", "-X", "GET", path]
    for key, value in params.items():
        cmd.extend(["-f", f"{key}={value}"])
    return json.loads(subprocess.check_output(cmd, text=True))


def daily_runs(now):
    since = now.replace(hour=0, minute=0, second=0, microsecond=0)
    repo = os.environ["GITHUB_REPOSITORY"]
    data = api(f"repos/{repo}/actions/workflows/train.yml/runs", branch="main", per_page=100,
               created=">=" + since.isoformat())
    return [r for r in data["workflow_runs"] if r["display_title"] in ("Daily Faisalabad model evaluation", "Recover daily Faisalabad training")
            and str(r["id"]) != os.environ["GITHUB_RUN_ID"]]


def trained(runs):
    for run in runs:
        if run["conclusion"] == "success":
            jobs = api(f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{run['id']}/jobs")
            if any(step["name"] == "Publish only qualifying model changes" and step["conclusion"] == "success"
                   for job in jobs["jobs"] for step in job.get("steps", [])):
                return True
    return False


def synced_today(now):
    repo = os.environ["GITHUB_REPOSITORY"]
    start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    runs = api(f"repos/{repo}/actions/workflows/reconcile.yml/runs", branch="main",
               status="success", per_page=100, created=">=" + start.isoformat())["workflow_runs"]
    for run in runs:
        jobs = api(f"repos/{repo}/actions/runs/{run['id']}/jobs")["jobs"]
        if any(job["name"] == "sync" and job["conclusion"] == "success" for job in jobs):
            return True
    return False


def backup_due(now, runs):
    if now.hour < 1 or (now.hour == 1 and now.minute < 17):
        return False
    if any(r["status"] != "completed" for r in runs):
        return False
    previous = [datetime.fromisoformat(r["created_at"].replace("Z", "+00:00")) for r in runs
                if r["display_title"] == "Recover daily Faisalabad training"]
    return not previous or now - max(previous) >= timedelta(hours=6)


def main():
    now = datetime.now(timezone.utc)
    if sys.argv[1] == "sync-preflight":
        needed = not synced_today(now)
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print(f"needed={str(needed).lower()}", file=output)
        return
    if sys.argv[1] == "sync-backup":
        # Give the overnight sync time to start. A freeze gets one attempt per day.
        if now.hour >= 4:
            repo = os.environ["GITHUB_REPOSITORY"]
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            attempts = api(f"repos/{repo}/actions/workflows/reconcile.yml/runs",
                           branch="main", per_page=1, created=">=" + start.isoformat())
            if not attempts["workflow_runs"]:
                subprocess.run(["gh","workflow","run","reconcile.yml","--ref","main","-f","automatic=true"], check=True)
                print("Requested the overdue daily Hopsworks reconciliation")
        return
    runs = daily_runs(now)
    if sys.argv[1] == "backup":
        if backup_due(now, runs) and not trained(runs):
            subprocess.run(["gh", "workflow", "run", "train.yml", "-f", "request_source=daily_timer"], check=True)
            print("Requested overdue daily training")
        return
    needed = not trained(runs)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print(f"needed={str(needed).lower()}", file=output)


if __name__ == "__main__":
    main()
