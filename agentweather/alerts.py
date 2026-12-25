"""Fixed project rules; non-AQI/UV limits are exploratory project conventions."""
from datetime import datetime
from zoneinfo import ZoneInfo


def aqi_category(value):
    """AirNow category for the whole-number US index displayed to the reader."""
    index = int(value + 0.5)
    for maximum, label in ((50, "Good"), (100, "Moderate"), (150, "Unhealthy for sensitive groups"),
                           (200, "Unhealthy"), (300, "Very unhealthy")):
        if index <= maximum:
            return label
    return "Hazardous"


RULES = [
    ("us_aqi", "high", 101, "AQI above the satisfactory range", "AirNow US AQI categories"),
    ("temperature_2m", "high", 40, "Very hot conditions", "Project threshold, not an official warning"),
    ("temperature_2m", "low", 5, "Cold conditions", "Project threshold, not an official warning"),
    ("precipitation", "high", 10, "High hourly precipitation", "Project threshold, not an official warning"),
    ("relative_humidity_2m", "high", 90, "High humidity", "Project threshold, not an official warning"),
    ("relative_humidity_2m", "low", 20, "Low humidity", "Project threshold, not an official warning"),
    ("uv_index", "high", 8, "Very high UV", "US EPA UV Index scale"),
    ("wind_speed_10m", "high", 10, "Strong wind", "Project threshold, not an official warning"),
]


def detect(rows):
    alerts = []
    for metric, operator, threshold, title, source in RULES:
        matches = [row for row in rows if (row[metric] >= threshold if operator == "high" else row[metric] <= threshold)]
        if matches:
            extreme = (max if operator == "high" else min)(matches, key=lambda row: row[metric])
            if metric == "us_aqi":
                title = "US AQI forecast · " + aqi_category(extreme[metric])
            alerts.append({"id": f"{metric}:{operator}:{threshold}", "metric": metric, "title": title,
                           "value": extreme[metric], "threshold": threshold, "operator": operator,
                           "target_time": extreme["target_time"], "source": source,
                           "wind_direction": extreme.get("wind_direction_10m") if metric == "wind_speed_10m" else None})
    return alerts


def audience_text(alerts):
    summary = "; ".join(f"{a['title']} ({a['metric']} {a['value']:.1f})" for a in alerts) or "No configured hazard threshold was crossed."
    return {"public": f"Experimental forecast: {summary} Check local official advisories before making plans.",
            "sensitive": f"Experimental forecast: {summary} People sensitive to heat, cold, sunlight, or poor air quality should check relevant local guidance.",
            "outdoor_workers": f"Experimental forecast: {summary} Review outdoor work timing, shelter, and weather updates with your supervisor."}


def report_summary(rows, alerts):
    issued = datetime.fromisoformat(rows[0]["issue_time"]).astimezone(ZoneInfo("Asia/Karachi")).strftime("%d %B %Y at %H:%M PKT")
    summary = f"Experimental Faisalabad outlook for the next 24 hours from {issued}. "
    summary += f"Temperature {min(r['temperature_2m'] for r in rows):.1f} to {max(r['temperature_2m'] for r in rows):.1f} C; "
    summary += f"US AQI {min(r['us_aqi'] for r in rows):.0f} to {max(r['us_aqi'] for r in rows):.0f}; "
    summary += f"maximum hourly rain probability {max(r['rain_probability'] for r in rows)*100:.0f}%. "
    summary += " ".join(a["title"]+"." for a in alerts)
    summary += " These model-based experimental forecasts are not official warnings."
    return summary
