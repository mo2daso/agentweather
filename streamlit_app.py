"""Read-only forecasts with dated provenance and optional technical details."""
from html import escape
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from agentweather.presentation import LABELS, feature_label, public_drift, snapshot_status, validate_forecast
from agentweather.alerts import aqi_category
from agentweather.weather_scene import weather_scene

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AgentWeather · Faisalabad", page_icon="🌤️", layout="wide")
st.html((ROOT / ".streamlit/forecast-style.html").read_text(encoding="utf-8-sig"))
st.html('<header class="aw-mast"><span class="aw-brand">AgentWeather</span><span class="aw-location">Faisalabad · Pakistan</span></header>')


@st.cache_resource(ttl=1800)
def dashboard_files(project_name, host):
    from agentweather.cloud import project
    return project().get_dataset_api()


@st.cache_data(max_entries=4, ttl=3600, show_spinner=False)
def immutable_snapshot(project_name, host, path, _files):
    from agentweather.cloud import read_dashboard_file
    return read_dashboard_file(_files, path)


@st.cache_data(ttl=60, show_spinner=False)
def snapshot(override="", modification_time=0):
    if override:
        return json.loads(Path(override).read_text(encoding="utf-8"))
    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:
        secrets = {}
    for name in ("HOPSWORKS_PROJECT", "HOPSWORKS_API_KEY", "HOPSWORKS_HOST"):
        if name in secrets:
            os.environ[name] = str(secrets[name])
    local_snapshot = ROOT / "data/dashboard/latest.json"
    if not os.getenv("HOPSWORKS_PROJECT") and os.getenv("AGENTWEATHER_PUBLIC_FEED") != "true" and local_snapshot.exists():
        return json.loads(local_snapshot.read_text(encoding="utf-8"))
    from agentweather.forecast_feed import read_feed
    import requests
    try:
        checkpoint = read_feed()
    except (requests.RequestException, ValueError, KeyError):
        checkpoint = None
    if checkpoint and snapshot_status(checkpoint["state"])[0] in ("current", "awaiting"):
        return checkpoint
    if os.getenv("HOPSWORKS_PROJECT") and os.getenv("HOPSWORKS_API_KEY"):
        from agentweather.cloud import read_published_dashboard
        name, host = os.environ["HOPSWORKS_PROJECT"], os.getenv("HOPSWORKS_HOST")
        try:
            files = dashboard_files(name, host)
            remote = read_published_dashboard(files, lambda client, path: immutable_snapshot(name, host, path, client))
        except Exception:
            if checkpoint:
                return checkpoint
            raise
        options = [remote, checkpoint] if checkpoint else [remote]
        return max(options, key=lambda item: pd.Timestamp(item["state"]["forecasts"][0]["issue_time"]))
    if checkpoint:
        return checkpoint
    path = ROOT / "data/dashboard/latest.json"
    if not path.exists():
        path = ROOT / "dashboard_data/retrospective.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.fragment(run_every="60s")
def render_dashboard():
    override = os.getenv("AGENTWEATHER_SNAPSHOT", "")
    toolbar, appearance = st.columns([2, 3])
    appearance.caption("Theme · Open the ⋮ menu to choose Light, Dark or System.")
    if toolbar.button("Refresh forecast", icon=":material/refresh:", help="Load the most recently published forecast."):
        snapshot.clear()
        st.rerun()
    local = Path(override) if override else ROOT / "data/dashboard/latest.json"
    try:
        payload = snapshot(override, local.stat().st_mtime_ns if local.exists() else 0)
        if payload is not None:
            validate_forecast(payload["state"]["forecasts"])
    except Exception:
        st.error("The forecast could not be loaded. Check the data connection or refresh after the next pipeline run.")
        return
    if payload is None:
        st.info("No saved forecast is available yet. Run the forecasting pipeline first.")
        st.stop()
    state, events = payload["state"], payload.get("events", [])
    status, message = snapshot_status(state)
    update_path = ROOT/"data/dashboard/update_status.json"
    if not override and state.get("cloud_status") not in ("read_from_feature_store", "published_from_feature_store") and update_path.exists():
        update = json.loads(update_path.read_text(encoding="utf-8"))
        if update["status"] == "failed" and pd.Timestamp(update["time"]) >= pd.Timestamp(state["created_at"]):
            st.warning("The latest update failed. Showing the last saved forecast with its original dates.")

    rows = state["forecasts"]
    data = pd.DataFrame(rows)
    data["Pakistan time"] = pd.to_datetime(data["target_time"], utc=True).dt.tz_convert("Asia/Karachi")
    data = data.set_index("Pakistan time")
    cutoff = pd.Timestamp(rows[0]["issue_time"]).tz_convert("Asia/Karachi")
    created = pd.Timestamp(state["created_at"]).tz_convert("Asia/Karachi")
    first_time, last_time = data.index[0], data.index[-1]
    temperatures = data["temperature_2m"]
    low, high = temperatures.min(), temperatures.max()
    span = high - low
    future = data.loc[data.index > pd.Timestamp.now(tz="UTC")]
    focus_time = future.index[0] if status in ("current", "awaiting") and not future.empty else first_time
    focus = data.loc[focus_time]
    focus_label = "Next forecast hour" if status in ("current", "awaiting") else "First forecast hour"
    scene = weather_scene(state)
    if scene:
        motion = appearance.toggle("Animate weather", value=True, key="weather_motion")
        scene = weather_scene(state, animate=motion)
    bars = "".join(
        f'<span class="{"aw-peak" if temp == high else "aw-hour"}" title="{hour:%d %b %H:%M} PKT · {temp:.1f} °C" style="height:{15 + 85 * (temp-low)/span if span else 50:.1f}%"></span>'
        for hour, temp in temperatures.items()
    )
    st.html(f"""
      <section class="aw-outlook" aria-label="Faisalabad forecast">
        <div><p class="aw-time">{first_time:%a, %d %b %Y} · 24-hour outlook</p>
          <h1>Faisalabad</h1>
          <div class="aw-reading"><strong>{focus['temperature_2m']:.1f} °C</strong>
          <span>{focus['relative_humidity_2m']:.0f}% humidity</span></div>
          <p>{focus_label} · {focus_time:%d %b, %H:%M} PKT</p></div>
        <div class="aw-profile">{scene}<p>Hourly temperature · <strong>{low:.1f}–{high:.1f} °C</strong></p>
          <div class="aw-bars" aria-hidden="true">{bars}</div>
          <div class="aw-axis"><span>{first_time:%d %b, %H:%M}</span><span>{last_time:%d %b, %H:%M} PKT</span></div>
          <p class="aw-peak-note">Warmest at {temperatures.idxmax():%H:%M} PKT</p></div>
      </section>""")
    reused = [src for src in state.get("source_manifest", []) if isinstance(src, dict) and src.get("reused_capture")]
    if reused:
        capture = min(pd.Timestamp(src["retrieved_at"]) for src in reused).tz_convert("Asia/Karachi")
        st.warning(f"Provider temporarily unavailable. This forecast uses a saved provider outlook retrieved {capture:%d %b at %H:%M} PKT.")
    if status in ("current", "awaiting"):
        st.info(message)
    else:
        st.warning(message)
    st.caption(f"Inputs through {cutoff:%d %b, %H:%M} PKT · Calculated {created:%d %b, %H:%M} PKT · Checks for updates every minute")

    cards = [("us_aqi", "Highest US AQI", "Higher index values mean poorer air quality. This is a model estimate, not a station reading."),
             ("temperature_2m", "Highest temperature", "The highest predicted temperature among these 24 hours."),
             ("rain_probability", "Highest hourly rain chance", "Chance of precipitation above 0.1 mm in an individual hour. This is not model accuracy or the probability for the entire day."),
             ("wind_speed_10m", "Highest wind speed", "Wind at 10 metres above ground, measured in metres per second.")]
    metric_icons = {"us_aqi": "air", "temperature_2m": "thermometer",
                    "rain_probability": "water_drop", "wind_speed_10m": "explore"}
    metric_columns = st.container(key="forecast_metrics").columns(4)
    for panel, (key, title, help_text) in zip(metric_columns, cards):
        value = float(data[key].max())
        value_text = f"{value*100:.0f}%" if key == "rain_probability" else f"{value:.1f} °C" if key == "temperature_2m" else f"{value:.1f} m/s" if key == "wind_speed_10m" else f"{value:.0f}"
        peak = data[key].idxmax()
        with panel.container(border=True):
            series = data[key] * 100 if key == "rain_probability" else data[key]
            st.metric(f":material/{metric_icons[key]}: {title}", value_text,
                      help=f"{help_text} The small chart shows this measure across the 24 forecast hours.",
                      chart_data=series.tolist(), chart_type="line")
            st.caption(f"First peak · {peak:%d %b, %H:%M} PKT")
            if key == "us_aqi":
                st.caption(aqi_category(value))
            elif key == "rain_probability":
                st.caption(f"Lowest chance · {series.min():.0f}%")
            else:
                unit = "°C" if key == "temperature_2m" else "m/s"
                st.caption(f"Lowest · {series.min():.1f} {unit}")

    tabs = st.tabs(["Forecast", "Alerts and agents", "Monitoring", "Explore the data", "Model explanations", "Sources and status"])
    display = data[list(LABELS)].copy()
    display["rain_probability"] *= 100
    with tabs[0]:
        st.subheader("The next 24 hours")
        periods = []
        for start in range(0, 24, 6):
            block = data.iloc[start:start + 6]
            first, last = block.index[0], block.index[-1]
            rain_peak = block["rain_probability"].max() * 100
            rain_label = "&lt;1%" if 0 < rain_peak < 1 else f"{rain_peak:.0f}%"
            temp = block["temperature_2m"]
            periods.append(f'<article class="aw-period"><time>{first:%a %d %b}</time>'
                           f'<h3>{first:%H:%M}–{last:%H:%M}</h3><strong>{temp.min():.0f}–{temp.max():.0f} °C</strong>'
                           f'<p>Peak rain chance <b>{rain_label}</b></p></article>')
        st.html('<section aria-label="Six-hour forecast periods in Pakistan time" class="aw-periods">' + "".join(periods) + '</section>')
        aqi = data["us_aqi"]
        bands = {"Good": "#65bb99", "Moderate": "#e2c35d", "Unhealthy for sensitive groups": "#e29a50",
                 "Unhealthy": "#d35c54", "Very unhealthy": "#9466a4", "Hazardous": "#953c62"}
        cells = []
        for hour, value in aqi.items():
            category = aqi_category(value)
            cells.append(f'<span style="background:{bands[category]}" title="{hour:%d %b %H:%M} PKT · US AQI {value:.0f} · {category}"></span>')
        st.html(f'<section class="aw-aqi"><div><h3>Air quality through the day</h3>'
                f'<p>Lowest {aqi.min():.0f} at {aqi.idxmin():%H:%M} · Highest {aqi.max():.0f} at {aqi.idxmax():%H:%M} PKT</p></div>'
                f'<strong>{aqi_category(aqi.max())} at the peak</strong><div class="aw-band">{"".join(cells)}</div>'
                f'<div class="aw-clock"><span>{data.index[0]:%d %b %H:%M}</span><span>{data.index[12]:%H:%M}</span><span>{data.index[-1]:%d %b %H:%M}</span></div></section>')
        st.subheader("Daily weather report")
        report_issue = state.get("report_issue_time") or rows[0]["issue_time"]
        report_local = pd.Timestamp(report_issue).tz_convert("Asia/Karachi")
        st.write(state["report"].replace(report_issue, f"{report_local:%d %b %Y, %H:%M} PKT"))
        if state.get("report_status") == "reused_daily_report":
            report_time = state.get("report_issue_time")
            st.caption("This is the saved daily report. Hourly charts below use the latest forecast." + (f" Report inputs: {pd.Timestamp(report_time).tz_convert('Asia/Karachi'):%d %b %Y, %H:%M} PKT." if report_time else ""))
        llm_calls = [e for e in events if e["kind"] == "llm_call"]
        if any(e.get("agent") == "Weather Report" and e.get("status", "").startswith("fallback") for e in llm_calls):
            st.caption("Report generated from the forecast template.")
        groups = {"Temperature": ["temperature_2m"], "Air quality": ["us_aqi"],
                  "Rain": ["precipitation", "rain_probability"], "Humidity": ["relative_humidity_2m"],
                  "UV": ["uv_index"], "Wind": ["wind_speed_10m", "wind_direction_10m"]}
        st.subheader("Hourly forecast")
        group = st.radio("Explore the hourly forecast", list(groups), horizontal=True)
        hours = display.index.strftime("%H:%M").tolist()
        chart_data = display.assign(hour=hours, date_time=display.index.strftime("%d %b %Y, %H:%M PKT"))
        for key in groups[group]:
            label = LABELS[key]
            st.caption(label)
            chart = alt.Chart(chart_data.reset_index(drop=True)).encode(
                x=alt.X("hour:O", sort=hours, title="Hour (PKT)",
                        axis=alt.Axis(values=hours[::4], labelAngle=0)),
                y=alt.Y(f"{key}:Q", title=None),
                tooltip=[alt.Tooltip("date_time:N", title="Forecast hour"),
                         alt.Tooltip(f"{key}:Q", title=label, format=".1f")],
            )
            if key == "wind_direction_10m":
                chart = chart.mark_circle(color="#429BA4", size=50)
            elif key == "precipitation":
                chart = chart.mark_bar(color="#429BA4")
            else:
                chart = chart.mark_line(color="#379E94", strokeWidth=2)
            st.altair_chart(chart.properties(height=200), width="stretch")
            if key == "wind_direction_10m":
                st.caption("Wind direction is measured clockwise from north. 0° and 360° both mean north.")
        with st.expander("Look up a forecast hour"):
            hour = st.selectbox("Forecast hour in Pakistan time", list(display.index),
                                format_func=lambda t: t.strftime("%a %d %b, %H:%M PKT"), key="hour_lookup")
            values = display.loc[hour]
            bearing = float(values["wind_direction_10m"]) % 360
            compass = ("N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW")[int((bearing+11.25)//22.5)%16]
            st.html(f'<div class="aw-wind"><div aria-hidden="true" class="aw-dial"><i style="transform:rotate({bearing:.1f}deg)">↑</i></div>'
                    f'<div><b>Wind from {compass} · {bearing:.0f}°</b><p>{values["wind_speed_10m"]:.1f} m/s at {hour:%H:%M} PKT</p></div></div>')
            st.table(pd.DataFrame({"Measure": list(LABELS.values()),
                                   "Forecast": [f"{values[key]:.1f}" for key in LABELS]}).set_index("Measure"))
        with st.expander("View or download all 24 hours"):
            csv = display.rename(columns=LABELS).round(2).to_csv(index_label="Target time (PKT)")
            st.download_button("Download hourly CSV", csv, file_name=f"faisalabad-{cutoff:%Y%m%d-%H%M}-PKT.csv",
                               mime="text/csv", key="forecast_csv")
            st.dataframe(display.rename(columns=LABELS).round(2), width="stretch")

    with tabs[1]:
        st.subheader("Forecast-based alerts")
        alerts = state.get("alerts", [])
        if not alerts:
            st.info("No configured hazard threshold was crossed in this forecast.")
        for alert in alerts:
            when = pd.Timestamp(alert["target_time"]).tz_convert("Asia/Karachi")
            title = aqi_category(alert["value"]) if alert["metric"] == "us_aqi" else alert["title"]
            st.warning(f"{title} · {LABELS.get(alert['metric'], alert['metric'])}: {alert['value']:.1f} · {when:%d %b, %H:%M} PKT")
        audience_labels = {"public": "General public", "sensitive": "Sensitive groups", "outdoor_workers": "Outdoor workers"}
        for audience, text in state.get("audience_messages", {}).items():
            st.markdown(f"**{audience_labels.get(audience, audience)}**")
            st.write(text)
        st.subheader("What the agents did")
        actions = {"saved": "Saved the hourly forecasts", "evaluated": "Checked the hazard rules", "written": "Wrote a weather report",
                   "skipped": "Kept the existing daily report", "training_requested": "Requested a model review and training",
                   "cooldown": "Kept the existing training request", "checked": "Completed monitoring checks"}
        symbols = {"Forecast": "↗", "Alert": "!", "Weather Report": "≡", "Drift": "Δ"}
        decisions = []
        for event in events:
            if event["kind"] != "decision":
                continue
            agent, action = event["agent"], event["action"]
            decisions.append(
                f'<li><span class="aw-agent-icon" aria-hidden="true">{symbols.get(agent, "·")}</span>'
                f'<div><strong>{escape(agent)}</strong><p>{escape(actions.get(action, action))}</p></div></li>'
            )
        if decisions:
            st.caption(f"Decisions for the {cutoff:%d %b, %H:%M} PKT forecast")
            st.html('<ul class="aw-agents" aria-label="Agent decisions">' + "".join(decisions) + '</ul>')
        else:
            st.info("No agent decisions were recorded for this issue.")
        with st.expander("Technical alert and agent records"):
            st.dataframe(pd.DataFrame(alerts), width="stretch")
            st.dataframe(pd.DataFrame([e for e in events if e["kind"] == "decision"]), width="stretch")

    with tabs[2]:
        st.subheader("Forecast monitoring")
        checks = state.get("drift", [])
        needing_review = sum(row["action"] == "request_training" for row in checks)
        waiting = sum(row["action"] == "insufficient_data" for row in checks)
        st.write(f"{needing_review} checks requested review. {waiting} checks need more matching data.")
        st.caption("Input checks compare recent values with training data. Error checks need at least 24 saved +24h forecasts whose target hours have passed. Missing outcomes never count as a successful check.")
        with st.expander("See monitoring scores and review thresholds"):
            st.dataframe(public_drift(checks).round(3), width="stretch")
        failures = [e for e in events if e["kind"] == "failure"]
        st.write(f"Failed calls recorded in this run: {len(failures)}")
        with st.expander("Failed calls and LLM request records"):
            st.dataframe(pd.DataFrame(failures), width="stretch")
            st.dataframe(pd.DataFrame([e for e in events if e["kind"] == "llm_call"]), width="stretch")

    with tabs[3]:
        st.caption("These plots describe the historical training candidate, not today's measurements.")
        figures = sorted((ROOT/"docs/eda/figures").glob("*.png"))
        if figures:
            choice = st.selectbox("Historical data plot", figures, format_func=lambda p: p.stem.replace("_", " "))
            st.image(str(choice))
        st.markdown("[Read the plot explanations](https://github.com/mo2daso/agentweather/blob/main/docs/EDA.md)")

    with tabs[4]:
        st.caption("These explanations describe a saved historical Ridge prediction. They are not explanations of today's forecast or of other model families.")
        st.markdown("[Forecast accuracy and public data checks](https://github.com/mo2daso/agentweather/blob/main/docs/FORECAST_AUDIT.md)")
        path = ROOT/"docs/explainability/ridge_shap.json"
        if path.exists():
            explanation = json.loads(path.read_text(encoding="utf-8"))
            choice = st.selectbox("Historical Ridge output, 24 hours ahead", explanation["outputs"], format_func=lambda row: LABELS[row["metric"]])
            contributions = pd.DataFrame(choice["contributions"])
            contributions["Input"] = contributions["feature"].map(feature_label)
            st.bar_chart(contributions.set_index("Input")[["shap_value"]].rename(columns={"shap_value": "Contribution to prediction"}))
            st.caption("Positive contributions raise this model prediction; negative ones lower it. These associations do not establish causes.")
        with st.expander("Model comparison: what MAE, RMSE and R-squared mean"):
            st.write("MAE is the average absolute error. RMSE gives large errors more weight. Lower MAE/RMSE is better. R-squared compares squared error with target variability and can be negative. These numbers measure historical evaluation, not a guarantee of live accuracy.")
            comparison = ROOT/"docs/model_comparison/scores.csv"
            if comparison.exists():
                table = pd.read_csv(comparison).query("horizon == 24").copy()
                table["metric"] = table["metric"].map(LABELS)
                st.dataframe(table[["family", "metric", "mae", "rmse", "r2"]].round(3), width="stretch")

    with tabs[5]:
        st.write("Training weather comes from ERA5 reanalysis via Open-Meteo. Historical US AQI, particles and UV come from archived CAMS model output. Current runs use recently retrieved provider model estimates. These sources are not independent Faisalabad station observations.")
        st.write("US AQI uses the US index, not a 1-5 category. AQI/UV rule categories reference AirNow and US EPA; other thresholds are documented project conventions.")
        if state.get("cloud_status") == "published_from_feature_store":
            st.write("This forecast was published from the Hopsworks Feature Store.")
        elif state.get("cloud_status") == "read_from_feature_store":
            st.write("This forecast was loaded from the Hopsworks Feature Store.")
        elif state.get("cloud_status") == "continuity_checkpoint":
            st.write("This forecast was generated from current provider data and published by GitHub Actions.")
        else:
            st.write("This dashboard is displaying a saved forecast snapshot.")
        with st.expander("Data provenance and service status"):
            st.json({"source_manifest": state.get("source_manifest"), "cloud_status": state.get("cloud_status", "not connected"), "registry_status": state.get("registry_status"), "mode": state["mode"]})
        st.markdown("Data: [Open-Meteo](https://open-meteo.com/), ECMWF/Copernicus ERA5 and CAMS. [Project status](https://github.com/mo2daso/agentweather/blob/main/docs/REQUIREMENTS.md).")


render_dashboard()
