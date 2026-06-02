import os
import json
import time
import requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GOOGLE_MAPS_API_KEY")
CACHE_DIR = Path("data")
CACHE_DIR.mkdir(exist_ok=True)


def search_cafes(query: str = "cafes in Melbourne CBD", max_results: int = 20) -> list[dict]:
    cache_file = CACHE_DIR / f"cafes_{query.replace(' ', '_')}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    cafes = []
    params = {"query": query, "type": "cafe", "key": API_KEY}

    while len(cafes) < max_results:
        resp = requests.get(
            "https://maps.googleapis.com/maps/api/place/textsearch/json",
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()
        cafes.extend(data.get("results", []))

        next_token = data.get("next_page_token")
        if not next_token or len(cafes) >= max_results:
            break
        time.sleep(2)  # Google requires a short delay before next_page_token is valid
        params = {"pagetoken": next_token, "key": API_KEY}

    cafes = cafes[:max_results]
    cache_file.write_text(json.dumps(cafes, indent=2))
    return cafes


def get_cafe_details(place_id: str) -> dict:
    cache_file = CACHE_DIR / f"reviews_{place_id}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    resp = requests.get(
        "https://maps.googleapis.com/maps/api/place/details/json",
        params={
            "place_id": place_id,
            "fields": "name,rating,price_level,formatted_address,reviews,user_ratings_total",
            "key": API_KEY,
        },
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json().get("result", {})
    cache_file.write_text(json.dumps(data, indent=2))
    return data


def load_all_cafes(query: str = "cafes in Melbourne CBD", max_results: int = 20) -> list[dict]:
    if not API_KEY:
        raise ValueError("GOOGLE_MAPS_API_KEY not set — add it to your .env file")

    cafes = search_cafes(query, max_results)
    results = []
    for cafe in cafes:
        details = get_cafe_details(cafe["place_id"])
        if details.get("reviews"):
            results.append(details)
    return results
