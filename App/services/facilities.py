"""Timeout-bounded Google Maps facility lookup."""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests

GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
PLACES_URL = "https://places.googleapis.com/v1/places:searchNearby"
PLACES_FIELD_MASK = "places.displayName,places.shortFormattedAddress"
SEARCH_RADIUS_METERS = 20000.0
COORDINATE_PATTERN = re.compile(r"^(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class FacilityLookupError(RuntimeError):
    user_message: str
    log_reason: str


def find_nearby_facilities(
    location_query: str,
    api_key: str | None,
    timeout: float = 5.0,
    session: requests.Session | None = None,
) -> list[dict[str, str]]:
    """Return up to three nearby hospitals without exposing provider details."""
    if not api_key:
        raise FacilityLookupError(
            "Nearby facility recommendations are not configured.",
            "GOOGLE_MAPS_API_KEY is unset",
        )
    if not 3 <= len(location_query) <= 50:
        raise FacilityLookupError(
            "Enter a valid postal code or ZIP code to search nearby facilities.",
            "location query length rejected",
        )

    client = session or requests.Session()
    try:
        coordinates = COORDINATE_PATTERN.match(location_query)
        if coordinates:
            # Browser coordinates need no geocoding round trip.
            latitude, longitude = float(coordinates[1]), float(coordinates[2])
        else:
            latitude, longitude = _geocode(client, location_query, api_key, timeout)

        places_response = client.post(
            PLACES_URL,
            json={
                "includedTypes": ["hospital"],
                "maxResultCount": 3,
                "locationRestriction": {
                    "circle": {
                        "center": {"latitude": latitude, "longitude": longitude},
                        "radius": SEARCH_RADIUS_METERS,
                    }
                },
            },
            headers={
                "X-Goog-Api-Key": api_key,
                "X-Goog-FieldMask": PLACES_FIELD_MASK,
            },
            timeout=timeout,
        )
        places_response.raise_for_status()
        places = places_response.json().get("places", [])
    except FacilityLookupError:
        raise
    except (requests.RequestException, ValueError, KeyError, TypeError) as error:
        raise FacilityLookupError(
            "Nearby facility recommendations are temporarily unavailable.",
            f"provider request failed: {type(error).__name__}",
        ) from error

    facilities = []
    for item in places[:3]:
        name = str((item.get("displayName") or {}).get("text", "")).strip()
        address = str(item.get("shortFormattedAddress", "")).strip()
        if name:
            facilities.append({"name": name, "address": address})
    return facilities


def _geocode(
    client: requests.Session, query: str, api_key: str, timeout: float
) -> tuple[float, float]:
    response = client.get(
        GEOCODE_URL,
        params={"address": query, "key": api_key},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    results = payload.get("results", [])
    if payload.get("status") != "OK" or not results:
        raise FacilityLookupError(
            "That location could not be resolved.",
            f"geocoding status={payload.get('status', 'missing')}",
        )
    location = results[0]["geometry"]["location"]
    return float(location["lat"]), float(location["lng"])
