import json
import os
import urllib.error
import urllib.request
import googlemaps
import numpy as np
from dotenv import load_dotenv

load_dotenv()

CACHE_PATH = os.path.join("data", "sinop_cache.json")
ROUTES_MATRIX_URL = "https://routes.googleapis.com/distanceMatrix/v2:computeRouteMatrix"


def get_api_key() -> str:
    key = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
    if key and not key.startswith("AIza...buraya"):
        return key

    secrets_path = os.path.join(".streamlit", "secrets.toml")
    if os.path.exists(secrets_path):
        with open(secrets_path, "r", encoding="utf-8") as f:
            for line in f:
                if "GOOGLE_MAPS_API_KEY" in line and "=" in line:
                    val = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val

    raise ValueError(
        "GOOGLE_MAPS_API_KEY bulunamadı. Lütfen .env dosyasına anahtarınızı ekleyin."
    )


def fetch_coordinates_gmaps(client: googlemaps.Client, locations: list[str]) -> list[dict]:
    """Geocoding API ile konumların enlem/boylam ve adres bilgilerini alır."""
    places = []
    for idx, query in enumerate(locations):
        results = client.geocode(query, region="tr", language="tr")
        if not results:
            raise ValueError(f"Koordinat bulunamadı: {query}")

        loc = results[0]["geometry"]["location"]
        places.append({
            "id": idx,
            "query": query,
            "name": results[0].get("formatted_address", query),
            "lat": float(loc["lat"]),
            "lng": float(loc["lng"]),
        })
    return places


def _waypoint_from_place(place: dict) -> dict:
    return {
        "waypoint": {
            "location": {
                "latLng": {
                    "latitude": place["lat"],
                    "longitude": place["lng"],
                }
            }
        }
    }


def fetch_driving_matrix_routes_api(api_key: str, places: list[dict]) -> np.ndarray:
    """Routes API (computeRouteMatrix) ile gerçek sürüş mesafesi (km) matrisi oluşturur."""
    n = len(places)
    matrix = np.zeros((n, n), dtype=float)

    headers = {
        "Content-Type": "application/json",
        "X-Goog-Api-Key": api_key,
        "X-Goog-FieldMask": "originIndex,destinationIndex,distanceMeters,condition",
    }

    batch_size = 8
    for i_start in range(0, n, batch_size):
        origins_slice = places[i_start : i_start + batch_size]
        for j_start in range(0, n, batch_size):
            dests_slice = places[j_start : j_start + batch_size]

            payload = {
                "origins": [_waypoint_from_place(p) for p in origins_slice],
                "destinations": [_waypoint_from_place(p) for p in dests_slice],
                "travelMode": "DRIVE",
                "routingPreference": "TRAFFIC_UNAWARE",
            }

            req = urllib.request.Request(
                ROUTES_MATRIX_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )

            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw_body = resp.read().decode("utf-8")
            except urllib.error.HTTPError as e:
                err_msg = e.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Routes API hatası ({e.code}): {err_msg}") from e

            records = []
            stripped = raw_body.strip()
            if stripped.startswith("["):
                records = json.loads(stripped)
            else:
                for line in stripped.splitlines():
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

            for item in records:
                o_local = item.get("originIndex", 0)
                d_local = item.get("destinationIndex", 0)
                r_idx = i_start + o_local
                c_idx = j_start + d_local

                if r_idx == c_idx:
                    matrix[r_idx][c_idx] = 0.0
                elif "distanceMeters" in item:
                    matrix[r_idx][c_idx] = round(float(item["distanceMeters"]) / 1000.0, 3)
                else:
                    matrix[r_idx][c_idx] = 9999.0

    return matrix


def get_locations_and_matrix(
    locations: list[str], force_refresh: bool = False
) -> tuple[list[dict], np.ndarray]:
    """Önbellekte varsa yükler; yoksa Geocoding + Routes API ile çekip kaydeder."""
    if os.path.exists(CACHE_PATH) and not force_refresh:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            cached = json.load(f)
        return cached["places"], np.array(cached["distance_matrix"], dtype=float)

    api_key = get_api_key()
    client = googlemaps.Client(key=api_key)

    places = fetch_coordinates_gmaps(client, locations)
    matrix = fetch_driving_matrix_routes_api(api_key, places)

    os.makedirs("data", exist_ok=True)
    with open(CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "places": places,
                "distance_matrix": matrix.tolist(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return places, matrix