import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import os
import pandas as pd
from agentweather import continuity

from agentweather.presentation import snapshot_status

class ContinuityTests(unittest.TestCase):
    def test_public_checkpoint_requires_every_agent_and_excludes_call_contents(self):
        import json
        root=Path(__file__).resolve().parents[1]
        sample=json.loads((root/"dashboard_data/retrospective.json").read_text())
        rows=sample["state"]["forecasts"]
        now=pd.Timestamp.now(tz="UTC").floor("h")
        for i,row in enumerate(rows,1):
            row.update(issue_time=now.isoformat(),target_time=(now+pd.Timedelta(hours=i)).isoformat())
        state=sample["state"]
        state.update(github_run_id="test", github_event="schedule", forecast_trigger="schedule", mode="experimental_live_model_estimates",cloud_status="continuity_checkpoint")
        sample["events"] = [{"kind":"forecast"} for _ in range(192)]
        sample["events"] += [{"kind":"decision","agent":agent,"action":"checked"} for agent in ("Forecast","Alert","Weather Report","Drift")]
        sample["events"].append({"kind":"llm_call","prompt":"private test string"})
        with TemporaryDirectory() as tmp, patch.dict(os.environ,CONTINUITY_DIR=tmp), patch.object(continuity,"ROOT",Path(tmp)):
            observations=pd.DataFrame({"x":[1.]},index=[now])
            observations.attrs["source_kind"]="current_forecast_API_estimates"
            continuity.save_run(sample,observations)
            public=(Path(tmp)/"data/dashboard/public.json").read_text()
            self.assertNotIn("private test string",public)
            published_state = json.loads(public)["state"]
            for key in ("github_run_id", "github_event", "forecast_trigger"):
                self.assertEqual(published_state[key], state[key])
            self.assertEqual(snapshot_status(state,now+pd.Timedelta(minutes=76))[0],"awaiting")
            sample["events"]=[e for e in sample["events"] if not (e["kind"]=="decision" and e["agent"]=="Drift")]
            with self.assertRaises(ValueError):
                continuity.save_run(sample,observations)

    def test_registry_identity_uses_selections_and_weights_across_line_endings(self):
        import json
        with TemporaryDirectory() as tmp:
            models = Path(tmp)
            (models / "registry").mkdir()
            (models / "experiment").mkdir()
            path = models / "registry/current.json"
            transport = models / "experiment/transport.json"
            registry = {"selections":{"a":{"artifact":"models/experiment", "family":"ridge"}}}
            path.write_bytes(json.dumps(registry, indent=2).replace("\n","\r\n").encode())
            transport.write_text('{"portable_sha256":"original"}')
            before = continuity.model_identity(models)
            path.write_bytes(json.dumps(registry).encode())
            self.assertEqual(before,continuity.model_identity(models))
            transport.write_text('{"portable_sha256":"changed"}')
            self.assertNotEqual(before,continuity.model_identity(models))

    def test_previous_hour_from_cdn_is_checked_against_published_branch(self):
        import base64
        import json
        from unittest.mock import Mock
        from agentweather.forecast_feed import read_feed
        root = Path(__file__).resolve().parents[1]
        original = json.loads((root / "dashboard_data/retrospective.json").read_bytes())
        now = pd.Timestamp.now(tz="UTC").floor("h")
        def forecast(issue):
            rows = [{**row,"issue_time":issue.isoformat(),"target_time":(issue + pd.Timedelta(hours=i)).isoformat()}
                    for i, row in enumerate(original["state"]["forecasts"],1)]
            return {"state":{"forecasts":rows}}
        previous = forecast(now - pd.Timedelta(hours=1))
        current = forecast(now)
        cdn, api = Mock(), Mock()
        cdn.json.return_value = previous
        api.json.return_value = {"content":base64.b64encode(json.dumps(current).encode()).decode()}
        with patch("agentweather.forecast_feed.requests.get", side_effect=[cdn,api]):
            self.assertEqual(read_feed(),current)
