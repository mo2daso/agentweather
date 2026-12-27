"""Read and publish the public, dated continuity forecast."""
import base64
import os
from pathlib import Path

import pandas as pd
import requests

from .presentation import validate_forecast

REPOSITORY = "mo2daso/agentweather"
BRANCH = "forecast-feed"
FILE = "faisalabad-latest.json"
API = f"https://api.github.com/repos/{REPOSITORY}"


def read_feed():
    response = requests.get(f"https://raw.githubusercontent.com/{REPOSITORY}/{BRANCH}/{FILE}",
                            params={"minute":int(pd.Timestamp.now().timestamp())//60}, timeout=8)
    if response.status_code == 404:
        # The raw CDN can cache a miss for a newly created branch or file.
        response = requests.get(f"{API}/contents/{FILE}", params={"ref":BRANCH},
                                headers={"Accept":"application/vnd.github.raw+json"}, timeout=8)
    response.raise_for_status()
    payload = response.json()
    validate_forecast(payload["state"]["forecasts"])
    return payload


def publish():
    import json
    from .common import ROOT
    session = requests.Session()
    session.headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    content = (ROOT / "data/dashboard/public.json").read_bytes()
    state = json.loads(content)["state"]
    url = f"{API}/contents/{FILE}"
    previous = session.get(url,params={"ref":BRANCH},timeout=20)
    body = {"branch":BRANCH,"message":"Update Faisalabad hourly forecast","content":base64.b64encode(content).decode()}
    if previous.status_code == 200:
        original = previous.json()
        old = json.loads(base64.b64decode(original["content"]))["state"]
        def stamp(s):
            return (pd.Timestamp(s["forecasts"][0]["issue_time"]),pd.Timestamp(s["created_at"]))
        if stamp(old) > stamp(state):
            raise ValueError("A newer forecast is already public")
        body["sha"] = original["sha"]
    elif previous.status_code != 404:
        previous.raise_for_status()
    saved = session.put(url,json=body,timeout=30)
    saved.raise_for_status()
    readback = session.get(url,params={"ref":saved.json()["commit"]["sha"]},timeout=20)
    readback.raise_for_status()
    if base64.b64decode(readback.json()["content"]) != content:
        raise RuntimeError("Public forecast readback differs")


if __name__ == "__main__":
    publish()
