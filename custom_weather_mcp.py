from datetime import datetime, timezone
from mcp.server.fastmcp import FastMCP
import requests
import os
from dotenv import load_dotenv

load_dotenv()

mcp = FastMCP("Weather MCP Server")


OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")


@mcp.tool()
def get_current_weather(city: str):

    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={
            "q": city,
            "appid": OPENWEATHER_API_KEY,
            "units": "metric"
        }
    )

    data = response.json()

    if response.status_code != 200:
        return data

    return {
        "city": data["name"],
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"]
    }


@mcp.tool()
def get_forecast(city: str):

    url = (
        "https://api.openweathermap.org/data/2.5/forecast"
    )

    params = {
        "q": city,
        "appid": OPENWEATHER_API_KEY,
        "units": "metric"
    }

    response = requests.get(
        url,
        params=params
    )

    data = response.json()

    # One entry every 3 hours, so group them by the city's local date
    days = {}

    for item in data["list"]:
        local_time = item["dt"] + data["city"]["timezone"]
        day = str(datetime.fromtimestamp(local_time, timezone.utc).date())
        days.setdefault(day, []).append(item)

    forecast = []

    # First 5 days: lowest and highest temperature, and the most common weather
    for day, items in list(days.items())[:5]:
        temps = [item["main"]["temp"] for item in items]
        weather = [item["weather"][0]["description"] for item in items]

        forecast.append(
            {
                "date": day,
                "low_c": min(temps),
                "high_c": max(temps),
                "weather": max(weather, key=weather.count)
            }
        )

    return {
        "city": city,
        "forecast": forecast
    }


if __name__ == "__main__":
    mcp.run()
