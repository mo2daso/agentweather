"""Hopsworks timer for the Faisalabad forecast. The forecast runs on GitHub."""
from datetime import datetime, timezone

import requests


WORKFLOW = "https://api.github.com/repos/mo2daso/agentweather/actions/workflows/hourly.yml"
VERIFY_STEP = "Verify the forecast through the dashboard reader"


def check_hour(client, now, get_token):
    hour = now.replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")
    response = client.get(f"{WORKFLOW}/runs", params={"branch": "main", "created": ">=" + hour,
                                                       "per_page": 100}, timeout=30)
    response.raise_for_status()
    for run in response.json()["workflow_runs"]:
        if run["status"] != "completed":
            return f"Run {run['id']} is already active for this hour."
        if run["conclusion"] == "success":
            jobs = client.get(run["jobs_url"], timeout=30)
            jobs.raise_for_status()
            if any(step["name"] == VERIFY_STEP and step["conclusion"] == "success"
                   for job in jobs.json()["jobs"] for step in job.get("steps", [])):
                return f"Run {run['id']} verified the dashboard this hour."
    response = client.post(
        f"{WORKFLOW}/dispatches",
        headers={"Authorization": "Bearer " + get_token()},
        json={"ref": "main", "inputs": {"trigger_source": "hopsworks_timer"}},
        timeout=30,
    )
    response.raise_for_status()
    return "Requested a GitHub Actions forecast. Its verification step will read the dashboard feed."


def dispatch_token():
    import hopsworks

    hopsworks.login()
    secret = hopsworks.get_secrets_api().get_secret("AGENTWEATHER_GITHUB_DISPATCH")
    if secret is None:
        raise RuntimeError("The forecast timer needs the AGENTWEATHER_GITHUB_DISPATCH secret.")
    return secret.value


if __name__ == "__main__":
    with requests.Session() as client:
        client.headers["Accept"] = "application/vnd.github+json"
        print(check_hour(client, datetime.now(timezone.utc), dispatch_token))
