"""Configure the free independent trigger for the existing public hourly workflow."""
import argparse
from datetime import datetime
import json
import os
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
import requests

API = "https://api.cron-job.org/jobs"
WORKFLOW = "https://api.github.com/repos/mo2daso/agentweather/actions/workflows/hourly.yml/dispatches"
TITLE = "AgentWeather Faisalabad hourly forecast"


def configure(minute):
    if not 0 <= minute <= 59:
        raise ValueError("Choose a minute within the hour")
    load_dotenv()
    key = os.getenv("CRONJOB_API_KEY")
    token = os.getenv("CRONJOB_GITHUB_TOKEN")
    if not key or not token:
        raise SystemExit("Set CRONJOB_API_KEY and CRONJOB_GITHUB_TOKEN in the local .env first")
    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + key

    def api(method, suffix="", **kwargs):
        response = session.request(method, API + suffix, timeout=30, allow_redirects=False, **kwargs)
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"Scheduler returned HTTP {response.status_code}")
        return response.json()

    jobs = [j for j in api("GET")["jobs"] if j["title"] == TITLE and j["url"] == WORKFLOW]
    if len(jobs) > 1:
        raise RuntimeError("Multiple matching forecast timers exist; review them before making changes")
    schedule = {"timezone":"UTC", "minutes":[minute], "hours":[-1], "mdays":[-1], "months":[-1], "wdays":[-1]}
    job = {"title":TITLE, "url":WORKFLOW, "requestMethod":1, "enabled":True, "saveResponses":False,
           "schedule":schedule, "notification":{"onFailure":True, "onFailureCount":1, "onDisable":True},
           "extendedData":{"headers":{"Authorization":"Bearer " + token, "Content-Type":"application/json",
                                      "Accept":"application/vnd.github+json", "User-Agent":"AgentWeather-hourly-timer"},
                           "body":json.dumps({"ref":"main", "inputs":{"trigger_source":"external_timer"}})}}
    if jobs:
        job_id = jobs[0]["jobId"]
        api("PATCH",f"/{job_id}",json={"job":job})
    else:
        job_id = api("PUT",json={"job":job})["jobId"]
    saved = api("GET",f"/{job_id}")["jobDetails"]
    if not saved["enabled"] or saved["schedule"]["minutes"] != [minute] or saved["url"] != WORKFLOW:
        raise RuntimeError("Saved timer configuration differs from requested configuration")
    print(f"Verified timer {job_id} at minute {minute:02d} each hour.")
    if saved.get("nextExecution"):
        print("Next execution", datetime.fromtimestamp(saved["nextExecution"],ZoneInfo("Asia/Karachi")).isoformat())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minute",default=7,type=int)
    configure(parser.parse_args().minute)
