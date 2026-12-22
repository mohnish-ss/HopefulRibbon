from __future__ import annotations

from App.services.facilities import FacilityLookupError


def test_homepage_contains_prominent_disclaimer(client):
    response = client.get("/")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "not a clinical tool" in page
    assert "cannot replace assessment by a qualified medical professional" in page


def test_valid_prediction_route_returns_class_and_probability(client, valid_payload):
    response = client.post("/predict", data=valid_payload)
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["predicted_class"] in {"B", "M"}
    assert 0 <= payload["malignant_probability"] <= 1
    assert 0 <= payload["confidence"] <= 1
    assert "not a medical diagnosis" in payload["disclaimer"]


def test_missing_input_returns_generic_validation_error(client, valid_payload):
    valid_payload.pop("texture")
    response = client.post("/predict", data=valid_payload)
    assert response.status_code == 400
    assert response.get_json() == {
        "error": "Invalid measurements. Check all required values and allowed ranges."
    }


def test_nonnumeric_input_returns_validation_error(client, valid_payload):
    valid_payload["texture"] = "private-health-value"
    response = client.post("/predict", data=valid_payload)
    assert response.status_code == 400
    assert response.get_json() == {
        "error": "Invalid measurements. Check all required values and allowed ranges."
    }
    assert "private-health-value" not in response.get_data(as_text=True)


def test_out_of_range_input_returns_validation_error(client, valid_payload):
    valid_payload["radius"] = "999"
    response = client.post("/predict", data=valid_payload)
    assert response.status_code == 400
    assert response.get_json() == {
        "error": "Invalid measurements. Check all required values and allowed ranges."
    }


def test_location_api_failure_is_nonfatal(app, client, valid_payload, monkeypatch):
    def fail_lookup(**kwargs):
        raise FacilityLookupError(
            "Nearby facility recommendations are temporarily unavailable.",
            "mocked timeout",
        )

    class MalignantResult:
        predicted_label = "M"
        display_label = "Malignant"
        malignant_probability = 0.8
        confidence = 0.8
        cautious_message = "The model classified the values as similar to malignant."

    monkeypatch.setattr("App.routes.find_nearby_facilities", fail_lookup)
    monkeypatch.setattr(
        app.extensions["prediction_service"], "predict", lambda _data: MalignantResult()
    )
    response = client.post("/predict", data=valid_payload)
    assert response.status_code == 200
    assert response.get_json()["facility_message"] == (
        "Nearby facility recommendations are temporarily unavailable."
    )


def test_disclaimer_is_present_in_prediction_result(client, valid_payload):
    payload = client.post("/predict", data=valid_payload).get_json()
    assert "Educational demonstration only" in payload["disclaimer"]


def test_non_javascript_form_submission_renders_result(client, valid_payload):
    response = client.post("/", data=valid_payload)
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "Malignant-class probability" in page
    assert "not a medical diagnosis" in page


class _MalignantResult:
    predicted_label = "M"
    display_label = "Malignant"
    malignant_probability = 0.8
    confidence = 0.8
    cautious_message = "The model classified the values as similar to malignant."


def test_non_javascript_submission_includes_facilities(
    app, client, valid_payload, monkeypatch
):
    monkeypatch.setattr(
        app.extensions["prediction_service"], "predict", lambda _d: _MalignantResult()
    )
    monkeypatch.setattr(
        "App.routes.find_nearby_facilities",
        lambda **_kwargs: [{"name": "Example Hospital", "address": "1 Main St"}],
    )
    page = client.post("/", data=valid_payload).get_data(as_text=True)
    assert "Example Hospital" in page


def test_non_javascript_submission_escapes_name(client, valid_payload):
    valid_payload["name"] = "<script>alert(1)</script>"
    page = client.post("/", data=valid_payload).get_data(as_text=True)
    assert "<script>alert(1)</script>" not in page


def test_form_ranges_come_from_model_metadata(app, client):
    ranges = app.extensions["prediction_service"].input_ranges
    page = client.get("/").get_data(as_text=True)
    assert f"Range: {ranges['radius']['min']}–{ranges['radius']['max']}" in page


def test_security_headers_are_set(client):
    response = client.get("/")
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "<script>" not in response.get_data(as_text=True).replace("<script src=", "")


def test_healthz_reports_ok(client):
    assert client.get("/healthz").get_json() == {"status": "ok"}


def test_missing_artifacts_return_503_not_500():
    from App import create_app

    app = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
            "RATELIMIT_ENABLED": False,
            "ARTIFACTS_REQUIRED": False,
            "MODEL_PATH": "/nonexistent/model.joblib",
        }
    )
    client = app.test_client()
    assert client.get("/healthz").status_code == 503
    assert client.get("/").status_code == 503
    assert client.post("/predict", data={}).status_code == 503


def test_predict_is_rate_limited(valid_payload):
    from App import create_app
    from tests.conftest import ARTIFACTS_PATH

    app = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
            "RATELIMIT_ENABLED": True,
            "PREDICT_RATE_LIMIT": "2 per minute",
            "MODEL_PATH": ARTIFACTS_PATH / "model.joblib",
            "MODEL_METADATA_PATH": ARTIFACTS_PATH / "model_metadata.json",
        }
    )
    client = app.test_client()
    statuses = [
        client.post("/predict", data=valid_payload).status_code for _ in range(3)
    ]
    assert statuses == [200, 200, 429]


def test_csrf_failure_returns_json_for_predict(valid_payload):
    from App import create_app
    from tests.conftest import ARTIFACTS_PATH

    app = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": True,
            "RATELIMIT_ENABLED": False,
            "MODEL_PATH": ARTIFACTS_PATH / "model.joblib",
            "MODEL_METADATA_PATH": ARTIFACTS_PATH / "model_metadata.json",
        }
    )
    response = app.test_client().post("/predict", data=valid_payload)
    assert response.status_code == 400
    assert "expired" in response.get_json()["error"]


def test_oversized_request_returns_413(app, client, valid_payload):
    app.config["MAX_CONTENT_LENGTH"] = 10
    assert client.post("/predict", data=valid_payload).status_code == 413
