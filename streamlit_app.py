"""Read-only dashboard; no expensive model training occurs during page requests."""
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AgentWeather · Faisalabad", page_icon="🌤️", layout="wide")
st.title("AgentWeather")
st.caption("Weather and US air quality · Faisalabad, Pakistan")


@st.cache_data(ttl=120)
def snapshot():
    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:
        secrets = {}
    for name in ("HOPSWORKS_PROJECT", "HOPSWORKS_API_KEY", "HOPSWORKS_HOST"):
        if name in secrets:
            os.environ[name] = str(secrets[name])
    if os.getenv("HOPSWORKS_PROJECT") and os.getenv("HOPSWORKS_API_KEY"):
        from agentweather.cloud import read_dashboard
        # Surface connection errors; do not silently present historical data as live.
        return read_dashboard()
    path = ROOT / "data/dashboard/latest.json"
    if not path.exists():
        path = ROOT / "dashboard_data/retrospective.json"
    return json.loads(path.read_text()) if path.exists() else None


payload = snapshot()
if payload is None:
    st.info("No forecast run is available. Train the models and run the four-agent pipeline first.")
    st.stop()
state, events = payload["state"], payload.get("events", [])
if state["mode"] == "retrospective":
    st.warning("Historical demonstration from the archived dataset. These are not forecasts for today's weather.")
else:
    st.warning("Experimental model-based forecast. Historical/live source compatibility is not validated. Not an official warning service.")
cutoff_text = pd.Timestamp(state['forecasts'][0]['issue_time']).tz_convert('Asia/Karachi').strftime('%d %b %Y, %H:%M')
created_text = pd.Timestamp(state['created_at']).tz_convert('Asia/Karachi').strftime('%d %b %Y, %H:%M')
st.caption(f"Data through {cutoff_text} PKT · Calculated {created_text} PKT")
data = pd.DataFrame(state["forecasts"])
data["Pakistan time"] = pd.to_datetime(data["target_time"], utc=True).dt.tz_convert("Asia/Karachi")
data = data.set_index("Pakistan time")
metrics = {"us_aqi": "US AQI", "temperature_2m": "Temperature (°C)", "precipitation": "Precipitation (mm/hour)",
           "rain_probability": "Rain probability (%)", "relative_humidity_2m": "Humidity (%)", "uv_index": "UV Index",
           "wind_speed_10m": "Wind speed (m/s)", "wind_direction_10m": "Wind direction (degrees from)"}
columns = st.columns(4)
for column, key in zip(columns, ["us_aqi", "temperature_2m", "rain_probability", "wind_speed_10m"]):
    maximum = data[key].max()
    column.metric("Peak " + metrics[key], f"{maximum*100:.0f}%" if key == "rain_probability" else f"{maximum:.1f}")
tabs = st.tabs(["Forecast", "Alerts and agents", "Monitoring", "Explore the data", "Model explanations", "Sources"])
display = data[list(metrics)].copy()
display['rain_probability'] *= 100
with tabs[0]:
    st.subheader("Next 24 hourly targets")
    st.write(state["report"].replace(state['forecasts'][0]['issue_time'], cutoff_text + ' PKT'))
    for start in range(0, len(metrics), 2):
        panels = st.columns(2)
        for panel, (key, label) in zip(panels, list(metrics.items())[start:start+2]):
            panel.caption(label)
            if key == "wind_direction_10m":
                panel.scatter_chart(data[[key]], height=180)
            else:
                panel.line_chart(display[[key]], height=180)
    st.caption("Rain probability refers to precipitation above 0.1 mm in each target hour. Wind direction wraps at north; it is not an ordinary linear quantity.")
    st.dataframe(display.rename(columns=metrics).round(2), width="stretch")
with tabs[1]:
    for audience, message in state.get("audience_messages", {}).items():
        st.markdown(f"**{audience.replace('_', ' ').title()}**")
        st.write(message)
    st.dataframe(pd.DataFrame(state.get("alerts", [])), width="stretch")
    st.subheader("Agent decisions")
    st.dataframe(pd.DataFrame([e for e in events if e["kind"] == "decision"]), width="stretch")
with tabs[2]:
    st.caption("Insufficient data means a check could not be made; it does not mean there is no drift. Historical and live comparisons remain experimental.")
    st.dataframe(pd.DataFrame(state.get("drift", [])), width="stretch")
    st.subheader("Failed calls and pipeline failures")
    st.dataframe(pd.DataFrame([e for e in events if e["kind"] == "failure"]), width="stretch")
    st.subheader("LLM calls, including deterministic fallbacks")
    st.dataframe(pd.DataFrame([e for e in events if e["kind"] == "llm_call"]), width="stretch")
with tabs[3]:
    figures = sorted((ROOT / "docs/eda/figures").glob("*.png"))
    if figures:
        selected = st.selectbox("EDA plot", figures, format_func=lambda p: p.stem.replace("_", " "))
        st.image(str(selected))
    st.markdown("[Read the EDA findings](https://github.com/mo2daso/agentweather/blob/main/docs/EDA.md)")
with tabs[4]:
    path = ROOT / "docs/explainability/ridge_shap.json"
    if path.exists():
        explanation = json.loads(path.read_text())
        st.write(explanation["scope"])
        choice = st.selectbox("Ridge +24h output", explanation["outputs"], format_func=lambda item: metrics[item["metric"]])
        st.bar_chart(pd.DataFrame(choice["contributions"]).set_index("feature"))
        st.caption("Positive SHAP values raise the candidate prediction relative to its background value; negative values lower it. These are model associations, not causal effects.")
    else:
        st.info("SHAP results have not been generated yet.")
    comparison = ROOT / "docs/model_comparison/scores.csv"
    if comparison.exists():
        st.dataframe(pd.read_csv(comparison).query("horizon == 24"), width="stretch")
with tabs[5]:
    st.write("Historical weather: ERA5 reanalysis via Open-Meteo. AQI, particles and UV: archived CAMS output via Open-Meteo. These are modelled series, not independent Faisalabad station observations.")
    st.write("US AQI uses the standard US index, not a 1–5 category. AQI and UV alert categories reference AirNow and US EPA; other thresholds are documented project conventions.")
    st.markdown("Data attribution: [Open-Meteo](https://open-meteo.com/), ECMWF/Copernicus ERA5 and CAMS. See the repository for data provenance and limitations.")
