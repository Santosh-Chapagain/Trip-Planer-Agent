from datetime import datetime, timezone
from math import radians, sin, cos, asin, sqrt
from urllib.parse import quote
import os
import time

import requests
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

load_dotenv()

mcp = FastMCP("Nepal MCP Server")

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")

# OpenStreetMap asks every app to send its name with each request
HEADERS = {"User-Agent": "NepalTravelAssistant/1.0"}

NOMINATIM = "https://nominatim.openstreetmap.org"

# Search words for each kind of place
PLACE_KINDS = {
    "hotel": ["hotel", "guest house"],
    "restaurant": ["restaurant"],
    "bus": ["bus station", "bus park", "ticket"],
}

RIDE_APPS = {
    "Pathao": "https://pathao.com/np/",
    "inDrive": "https://indrive.com/",
}


# =========================
# Helpers
# =========================

def ask_nominatim(path, params):
    # Nominatim allows at most 1 request per second
    time.sleep(1)
    # English names, because many places in Nepal are also named in Devanagari
    params = {**params, "format": "jsonv2", "accept-language": "en"}
    response = requests.get(f"{NOMINATIM}/{path}", params=params, headers=HEADERS, timeout=15)
    response.raise_for_status()
    return response.json()


def distance_km(lat1, lon1, lat2, lon2):
    # Straight-line distance between two points on Earth
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return round(6371 * 2 * asin(sqrt(a)), 1)


def map_link(lat, lon):
    return f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"


def box_around(lat, lon, radius_km):
    # A square around the point. 1 degree is about 111 km.
    d = radius_km / 111
    return f"{lon - d},{lat + d},{lon + d},{lat - d}"


# =========================
# Place tools (OpenStreetMap)
# =========================

@mcp.tool()
def find_place(name: str):
    """Find a place in Nepal by name. Returns its coordinates."""
    try:
        results = ask_nominatim("search", {"q": name, "countrycodes": "np", "limit": 1})
    except requests.RequestException:
        return {"error": "Map search is not working right now"}

    if not results:
        return {"error": f"No place called {name} found in Nepal"}

    place = results[0]
    return {
        # The name the user asked for. The map's own name can be a street nearby.
        "name": name,
        "full_name": place["display_name"],
        "lat": float(place["lat"]),
        "lon": float(place["lon"]),
    }


@mcp.tool()
def place_name(lat: float, lon: float):
    """Turn coordinates into a place name, such as Thamel, Kathmandu."""
    try:
        place = ask_nominatim("reverse", {"lat": lat, "lon": lon, "zoom": 16})
    except requests.RequestException:
        return {"error": "Map search is not working right now"}

    if "error" in place:
        return {"error": "This location is not on the map"}

    address = place.get("address", {})
    area = (address.get("neighbourhood") or address.get("suburb")
            or address.get("quarter") or address.get("village") or "")
    city = (address.get("city") or address.get("town") or address.get("municipality")
            or address.get("county") or "")
    return {
        "name": ", ".join(part for part in [area, city] if part) or place["display_name"],
        "in_nepal": address.get("country_code") == "np",
    }


@mcp.tool()
def nearby(lat: float, lon: float, kind: str, radius_km: float = 2):
    """Find hotels, restaurants or bus parks near a point. kind: hotel, restaurant or bus."""
    if kind not in PLACE_KINDS:
        return {"error": f"kind must be one of {list(PLACE_KINDS)}"}

    radius_km = min(radius_km, 10)
    places = {}

    for word in PLACE_KINDS[kind]:
        try:
            results = ask_nominatim("search", {
                "q": word, "viewbox": box_around(lat, lon, radius_km), "bounded": 1,
                "limit": 40, "extratags": 1,
            })
        except requests.RequestException:
            return {"error": "Map search is not working right now"}

        for result in results:
            name = result["name"]
            # Skip places with no real name, such as one just called "Hotel"
            if not name or name.lower() in PLACE_KINDS[kind] or name in places:
                continue
            # Skip areas and crossroads named after a place, such as "Paras Bus Park Chowk"
            if result.get("category") == "place":
                continue
            extra = result.get("extratags") or {}
            place_lat, place_lon = float(result["lat"]), float(result["lon"])
            places[name] = {
                "name": name,
                "distance_km": distance_km(lat, lon, place_lat, place_lon),
                "map": map_link(place_lat, place_lon),
                "website": extra.get("website") or extra.get("contact:website"),
                "phone": extra.get("phone") or extra.get("contact:phone"),
            }

    # Nearest first. Only 10, to keep the prompts short.
    nearest = sorted(places.values(), key=lambda place: place["distance_km"])
    return {"kind": kind, "places": [p for p in nearest if p["distance_km"] <= radius_km][:10]}


@mcp.tool()
def locate_places(names: list[str], lat: float, lon: float):
    """Add a map link and the distance from a point to each place name, such as places to visit found by search."""
    located = []

    for name in names[:8]:
        try:
            # Prefer places around the point, so "Peace Pagoda" finds the one in Pokhara
            results = ask_nominatim("search", {
                "q": name, "countrycodes": "np", "limit": 1,
                "viewbox": box_around(lat, lon, 30),
            })
        except requests.RequestException:
            results = []

        if results:
            place_lat, place_lon = float(results[0]["lat"]), float(results[0]["lon"])
            located.append({
                "name": name,
                "distance_km": distance_km(lat, lon, place_lat, place_lon),
                "map": map_link(place_lat, place_lon),
            })
        else:
            # Not on the map: still keep it, with a map search instead of a pin
            located.append({"name": name, "distance_km": None,
                            "map": f"https://www.google.com/maps/search/?api=1&query={quote(name + ', Nepal')}"})

    return {"places": located}


@mcp.tool()
def route_link(start: str, end: str):
    """Google Maps route between two places (names or 'lat,lon'), plus ride app links."""
    route = ("https://www.google.com/maps/dir/?api=1"
             f"&origin={quote(start)}&destination={quote(end)}&travelmode=driving")
    return {"route": route, "ride_apps": RIDE_APPS}


# =========================
# Weather tools (OpenWeather)
# =========================

def weather_params(city, lat, lon):
    # Coordinates work for small villages that OpenWeather may not know by name
    params = {"appid": OPENWEATHER_API_KEY, "units": "metric"}
    if lat is not None and lon is not None:
        params.update({"lat": lat, "lon": lon})
    else:
        params["q"] = city
    return params


@mcp.tool()
def get_current_weather(city: str, lat: float | None = None, lon: float | None = None):

    response = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params=weather_params(city, lat, lon),
        timeout=15
    )

    data = response.json()

    if response.status_code != 200:
        return data

    return {
        "city": city,
        "temperature_c": data["main"]["temp"],
        "feels_like_c": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "condition": data["weather"][0]["description"],
        "wind_speed": data["wind"]["speed"]
    }


@mcp.tool()
def get_forecast(city: str, lat: float | None = None, lon: float | None = None):

    response = requests.get(
        "https://api.openweathermap.org/data/2.5/forecast",
        params=weather_params(city, lat, lon),
        timeout=15
    )

    data = response.json()

    if response.status_code != 200:
        return data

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
