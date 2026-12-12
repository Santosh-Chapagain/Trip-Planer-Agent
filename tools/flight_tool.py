import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("AVIATIONSTACK_API_KEY")


def search_flights(origin, destination):
    params = {
        "access_key": API_KEY,
        "dep_iata": origin,
        "arr_iata": destination,
        "limit": 5,
    }

    response = requests.get("http://api.aviationstack.com/v1/flights", params=params)
    data = response.json()

    results = []
    for flight in data.get("data", []):
        results.append({
            "airline": flight["airline"]["name"],
            "flight_number": flight["flight"]["iata"],
            "from": flight["departure"]["airport"],
            "to": flight["arrival"]["airport"],
            "departure": flight["departure"]["scheduled"],
            "arrival": flight["arrival"]["scheduled"],
            "status": flight["flight_status"],
        })

    return results
