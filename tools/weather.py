from urllib.parse import quote

import requests


def get_weather(city: str) -> str:
    city = (city or "").strip()
    if not city:
        return "Error: 'city' cannot be empty"

    try:
        encoded_city = quote(city)
        response = requests.get(
            f"https://wttr.in/{encoded_city}?format=%t+%c+%w",
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0"},
        )

        print("...")

        if response.status_code != 200:
            return f"Error: weather service returned status {response.status_code}"

        weather = response.text.strip()
        if not weather:
            return f"Error: empty weather response for '{city}'"

        print("weatehr")

        return f"The act-weather in {city} is {weather}"
    except requests.exceptions.RequestException as e:
        return f"Error: {e}"


TOOL_FUNCTIONS = {
    "get_weather": get_weather,
}