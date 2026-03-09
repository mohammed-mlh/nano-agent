from datetime import datetime, timezone
from urllib.parse import quote

import requests

from config import GOOGLE_CALENDAR_API_KEY, GOOGLE_CALENDAR_ID

BASE_URL = "https://www.googleapis.com/calendar/v3"


def list_calendar_events(
    max_results: int = 10,
    time_min: str | None = None,
) -> str:
    calendar_id = (GOOGLE_CALENDAR_ID or "").strip()
    if not calendar_id:
        return "Error: GOOGLE_CALENDAR_ID is not configured"

    if not GOOGLE_CALENDAR_API_KEY:
        return "Error: GOOGLE_CALENDAR_API_KEY is not configured"

    if max_results < 1:
        max_results = 1
    if max_results > 50:
        max_results = 50

    if not time_min:
        time_min = datetime.now(timezone.utc).isoformat()

    try:
        encoded_calendar_id = quote(calendar_id, safe="")
        response = requests.get(
            f"{BASE_URL}/calendars/{encoded_calendar_id}/events",
            params={
                "key": GOOGLE_CALENDAR_API_KEY,
                "singleEvents": "true",
                "orderBy": "startTime",
                "timeMin": time_min,
                "maxResults": max_results,
            },
            timeout=10,
        )
    except requests.exceptions.RequestException as e:
        return f"Error: {e}"

    if response.status_code != 200:
        return f"Error: calendar service returned status {response.status_code} - {response.text}"

    data = response.json()
    items = data.get("items", [])
    if not items:
        return f"No upcoming events found for calendar '{calendar_id}'."

    lines = []
    for i, event in enumerate(items, start=1):
        summary = str(event.get("summary") or "Untitled event")
        start_data = event.get("start", {})
        start_value = start_data.get("dateTime") or start_data.get("date") or "Unknown start"
        lines.append(f"{i}. {summary} ({start_value})")

    return "\n".join(lines)


TOOL_FUNCTIONS = {
    "list_calendar_events": list_calendar_events,
}
