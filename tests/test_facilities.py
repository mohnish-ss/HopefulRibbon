from __future__ import annotations

import pytest
import requests

from App.services.facilities import FacilityLookupError, find_nearby_facilities


class TimeoutSession:
    def get(self, *args, **kwargs):
        raise requests.Timeout("provider timed out")

    post = get


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


PLACES_PAYLOAD = {
    "places": [
        {
            "displayName": {"text": "Example Hospital"},
            "shortFormattedAddress": "123 Example Street",
        },
        {
            "displayName": {"text": "Second Clinic"},
            "shortFormattedAddress": "456 Sample Avenue",
        },
    ]
}


class RecordingSession:
    def __init__(self):
        self.get_calls = []
        self.post_calls = []

    def get(self, url, **kwargs):
        self.get_calls.append((url, kwargs))
        return FakeResponse(
            {
                "status": "OK",
                "results": [{"geometry": {"location": {"lat": 45.4, "lng": -75.7}}}],
            }
        )

    def post(self, url, **kwargs):
        self.post_calls.append((url, kwargs))
        return FakeResponse(PLACES_PAYLOAD)


def test_location_api_failure_is_wrapped_without_provider_details():
    with pytest.raises(FacilityLookupError) as captured:
        find_nearby_facilities("K1A 0B1", "test-key", session=TimeoutSession())
    assert (
        captured.value.user_message
        == "Nearby facility recommendations are temporarily unavailable."
    )
    assert "provider timed out" not in captured.value.user_message


def test_postal_code_is_geocoded_then_searched_with_places_new():
    session = RecordingSession()
    facilities = find_nearby_facilities("K1A 0B1", "test-key", session=session)
    assert facilities == [
        {"name": "Example Hospital", "address": "123 Example Street"},
        {"name": "Second Clinic", "address": "456 Sample Avenue"},
    ]
    assert len(session.get_calls) == 1
    url, kwargs = session.post_calls[0]
    assert url.startswith("https://places.googleapis.com/v1/")
    assert kwargs["headers"]["X-Goog-Api-Key"] == "test-key"
    assert kwargs["json"]["locationRestriction"]["circle"]["center"] == {
        "latitude": 45.4,
        "longitude": -75.7,
    }


def test_coordinates_skip_geocoding():
    session = RecordingSession()
    find_nearby_facilities("45.400000,-75.700000", "test-key", session=session)
    assert session.get_calls == []
    assert len(session.post_calls) == 1


def test_missing_api_key_is_reported_as_not_configured():
    with pytest.raises(FacilityLookupError):
        find_nearby_facilities("K1A 0B1", None, session=RecordingSession())
