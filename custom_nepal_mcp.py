from datetime import datetime, timezone
from functools import lru_cache
from math import radians, sin, cos, asin, sqrt
from urllib.parse import quote
import os
import re
import sys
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

# A second map service, with the same OpenStreetMap places but no phone numbers. It names the
# user's location, and helps when Nominatim fails: Nominatim can refuse a server that shares
# its address with many other apps, as on free hosting.
PHOTON = "https://photon.komoot.io"
NEPAL_BOX = "80.0,26.3,88.3,30.5"  # west, south, east, north

# How Photon names the kinds of places that "nearby" looks for
PHOTON_KINDS = {
    "hotel": "tourism:hotel",
    "guest house": "tourism:guest_house",
    "restaurant": "amenity:restaurant",
    "bus station": "amenity:bus_station",
    "travel agency": "shop:travel_agency",
}

# Search words for each kind of place
PLACE_KINDS = {
    "hotel": ["hotel", "guest house"],
    "restaurant": ["restaurant"],
    "bus": ["bus station", "bus park", "ticket"],
    "agency": ["travel agency"],
}

# Words that say what a place is, but not which one. A place called only "Home Stay" or
# "Travel & Tours Pvt.Ltd" can't be found again by its name, so it is skipped.
COMMON_WORDS = {"hotel", "lodge", "resort", "guest", "house", "guesthouse", "home", "stay", "homestay",
                "restaurant", "bus", "station", "stop", "park", "buspark", "ticket", "counter",
                "travel", "travels", "tour", "tours", "agency", "and", "the", "pvt", "ltd"}

# A name with one of these extra words is another place: "Phewa Lake" is not "Phewa Lake Hotel"
BUSINESS_WORDS = {"hotel", "lodge", "resort", "guest", "guesthouse", "homestay", "restaurant", "cafe",
                  "road", "marg", "marga", "school", "bank", "shop", "store"}

RIDE_APPS = {
    "Pathao": "https://pathao.com/np/",
    "inDrive": "https://indrive.com/",
}


# =========================
# Helpers
# =========================

last_request = 0.0  # when the last map request was sent
use_photon_until = 0.0  # after Nominatim fails, Photon is used until this time


# For every map task except the user's location: asks Nominatim, which also knows phone
# numbers, and Photon only if Nominatim does not answer.
# Remembers the last 1000 answers, so the same place is asked only once.
# A failed request is not remembered.
@lru_cache(maxsize=1000)
def ask_map(path, **params):
    global use_photon_until
    if time.monotonic() >= use_photon_until:
        try:
            return ask_nominatim(path, **params)
        except requests.RequestException as error:
            # Shown in the server log, without the address, which has the user's location.
            # Try Nominatim again in a minute, not on every call.
            reason = type(error).__name__ if error.response is None else f"HTTP {error.response.status_code}"
            print(f"Nominatim failed ({reason}), using Photon", file=sys.stderr, flush=True)
            use_photon_until = time.monotonic() + 60
    return ask_photon(path, **params)


def ask_nominatim(path, **params):
    global last_request
    # Nominatim allows at most 1 request per second: wait only for what is left of that second
    time.sleep(max(0, last_request + 1 - time.monotonic()))
    last_request = time.monotonic()
    # English names, because many places in Nepal are also named in Devanagari
    params = {**params, "format": "jsonv2", "accept-language": "en"}
    response = requests.get(f"{NOMINATIM}/{path}", params=params, headers=HEADERS, timeout=15)
    response.raise_for_status()
    return response.json()


# Asks Photon the same question, and gives the answer in the same form as Nominatim.
# Photon has no phone numbers or websites of places.
def ask_photon(path, **params):
    if path == "reverse":
        query = {"lat": params["lat"], "lon": params["lon"], "radius": 5, "limit": 1}
    else:
        query = {"q": params["q"], "bbox": NEPAL_BOX, "limit": 40}
        if "viewbox" in params:
            west, north, east, south = map(float, params["viewbox"].split(","))
            query["bbox"] = f"{west},{south},{east},{north}"
            if params["q"] in PHOTON_KINDS:
                # "hotel" means every hotel in the box, not only those with "hotel" in the name
                path = "reverse"
                query = {"lat": (north + south) / 2, "lon": (east + west) / 2, "limit": 40,
                         "radius": (north - south) / 2 * 111, "osm_tag": PHOTON_KINDS[params["q"]]}

    response = requests.get(f"{PHOTON}/{'api' if path == 'search' else path}",
                            params={**query, "lang": "en"}, headers=HEADERS, timeout=15)
    response.raise_for_status()

    places = []
    for feature in response.json()["features"]:
        place = feature["properties"]
        if place.get("countrycode") != "NP" and "q" in params:
            continue  # the box around Nepal also has parts of India and China
        name = place.get("name", "")
        # A village is its own town: the map gives no city for it
        area = place.get("district") or ""
        city = place.get("city") or (name if place.get("osm_key") == "place" else place.get("county", ""))
        full_name = [name, place.get("district"), place.get("city"), place.get("county"),
                     place.get("state"), place.get("country")]
        places.append({
            "name": name,
            "display_name": ", ".join(dict.fromkeys(part for part in full_name if part)),
            "lat": feature["geometry"]["coordinates"][1],
            "lon": feature["geometry"]["coordinates"][0],
            "category": place.get("osm_key"),
            # "Bharatpur-10" is only a ward number, not an area people know
            "address": {"suburb": "" if area[-1:].isdigit() else area, "city": city,
                        "country_code": place.get("countrycode", "").lower()},
        })

    if "q" not in params:  # the name of one point
        return places[0] if places else {"error": "Not on the map"}
    return places[:params["limit"]]


def distance_km(lat1, lon1, lat2, lon2):
    # Straight-line distance between two points on Earth
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    a = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return round(6371 * 2 * asin(sqrt(a)), 1)


def words(name):
    return re.findall(r"\w+", name.lower())


# False for a name with only common words and numbers, such as "Home Stay #16"
def has_own_name(name):
    return any(word not in COMMON_WORDS and not word.isdigit() for word in words(name))


# True if the map's answer is really the place we asked for. The map always gives its best guess:
# for "Annapurna View Homestay" it once gave a campground 20 km away.
def is_same_place(asked, result):
    if result.get("category") == "highway":
        return False
    asked, found = words(asked.split(",")[0]), words(result["name"])
    if "".join(asked) == "".join(found):  # "Pokhara Buspark" and "Pokhara Bus Park"
        return bool(found)
    extra = set(found) - set(asked)
    missing = set(asked) - set(found)
    return bool(found) and not extra & BUSINESS_WORDS and missing <= {"village", "town", "bazaar"}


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
        results = ask_map("search", q=name, countrycodes="np", limit=1)
    except requests.RequestException:
        return {"error": "Map search is not working right now", "map_down": True}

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
    # Photon first, because Nominatim may refuse the hosted app. Nominatim if Photon fails.
    try:
        place = ask_photon("reverse", lat=lat, lon=lon)
    except requests.RequestException:
        try:
            place = ask_nominatim("reverse", lat=lat, lon=lon, zoom=16)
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
    """Find places near a point. kind: hotel, restaurant, bus or agency (travel agencies)."""
    if kind not in PLACE_KINDS:
        return {"error": f"kind must be one of {list(PLACE_KINDS)}"}

    radius_km = min(radius_km, 10)
    places = {}

    for word in PLACE_KINDS[kind]:
        try:
            results = ask_map("search", q=word, viewbox=box_around(lat, lon, radius_km),
                              bounded=1, limit=40, extratags=1)
        except requests.RequestException:
            return {"error": "Map search is not working right now"}

        for result in results:
            name = result["name"]
            if not has_own_name(name) or name in places:
                continue
            # Skip areas, crossroads and roads named after a place, such as "Paras Bus Park Chowk"
            if result.get("category") in ("place", "highway"):
                continue
            extra = result.get("extratags") or {}
            place_lat, place_lon = float(result["lat"]), float(result["lon"])
            places[name] = {
                "name": name,
                "distance_km": distance_km(lat, lon, place_lat, place_lon),
                "lat": place_lat,
                "lon": place_lon,
                "website": extra.get("website") or extra.get("contact:website"),
                "phone": extra.get("phone") or extra.get("contact:phone"),
            }

    # Nearest first. Only 10, to keep the prompts short.
    nearest = sorted(places.values(), key=lambda place: place["distance_km"])
    return {"kind": kind, "places": [p for p in nearest if p["distance_km"] <= radius_km][:10]}


@mcp.tool()
def locate_places(names: list[str], lat: float, lon: float, radius_km: float = 20):
    """Find each place by name around a point, such as places to visit found by search.
    Gives its position, distance and name on the map, or empty values if the map does not have it."""
    located = []

    for name in names[:8]:
        try:
            # Only places around the point, so "Peace Pagoda" finds the one in Pokhara
            results = ask_map("search", q=name, countrycodes="np", limit=5,
                              viewbox=box_around(lat, lon, radius_km), bounded=1)
        except requests.RequestException:
            results = []

        match = next((result for result in results if is_same_place(name, result)), None)
        if match:
            place_lat, place_lon = float(match["lat"]), float(match["lon"])
            located.append({"name": name, "map_name": match["name"], "lat": place_lat, "lon": place_lon,
                            "distance_km": distance_km(lat, lon, place_lat, place_lon)})
        else:
            # Not on the map: no position is better than a wrong one
            located.append({"name": name, "map_name": "", "lat": None, "lon": None, "distance_km": None})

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
