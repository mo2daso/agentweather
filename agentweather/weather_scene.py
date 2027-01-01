"""Decorative weather scenes driven by the provider's issue-hour conditions."""
from html import escape
import math

import pandas as pd


def issue_conditions(payload, cutoff):
    hourly = payload.get("hourly", {})
    try:
        i = hourly["time"].index(cutoff.strftime("%Y-%m-%dT%H:%M"))
        code, light, temperature = (hourly[k][i] for k in ("weather_code", "is_day", "temperature_2m"))
        if light not in (0, 1) or not isinstance(code, int) or not math.isfinite(temperature):
            return None
    except (KeyError, ValueError, IndexError, TypeError):
        return None
    return {"code":code, "is_day":light, "temperature":temperature, "hour":cutoff.isoformat()}


def scene_type(code):
    if code in (95, 96, 97, 99):
        return "storm", "Thunderstorms"
    if code in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82):
        return "rain", "Rain or drizzle"
    if code in (71, 73, 75, 77, 85, 86):
        return "snow", "Snow"
    if code in (45, 48):
        return "fog", "Fog"
    return {0:("clear","Clear sky"), 1:("clear","Mainly clear"), 2:("cloud","Partly cloudy"),
            3:("overcast","Overcast")}.get(code, ("neutral","Sky conditions unavailable"))


def weather_scene(state, animate=True):
    source = next((s for s in state.get("source_manifest", []) if isinstance(s, dict) and s.get("source") == "weather"), {})
    condition = source.get("conditions")
    if not condition or source.get("reused_capture"):
        return ""
    kind, label = scene_type(condition["code"])
    local = pd.Timestamp(condition["hour"]).tz_convert("Asia/Karachi")
    night = not condition["is_day"]
    cold = condition["temperature"] <= 10
    if cold:
        label += " · Cold"
    particles = ""
    if kind in ("rain","storm","snow"):
        particles = "".join(f'<i style="--x:{(i*17)%97}%;--d:{-i*.17:.2f}s"></i>' for i in range(14))
    return f"""<div class="aw-scene {'motion' if animate else 'still'} {kind} {'night' if night else 'day'} {'cold' if cold else ''}">
      <div class="aw-sky" aria-hidden="true"><span class="aw-orb"></span><span class="aw-cloud c1"></span>
      <span class="aw-cloud c2"></span><span class="aw-mist"></span><div class="aw-drops">{particles}</div>
      <div class="aw-city"></div></div>
      <div class="aw-scene-caption"><strong>{escape(label)}</strong><small>Weather estimate · {local:%d %b, %H:%M} PKT</small></div></div>"""
