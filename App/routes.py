"""Web routes for the educational classifier."""

from __future__ import annotations

import math

from flask import Blueprint, abort, current_app, jsonify, render_template, request

from .extensions import limiter
from .forms import ServiceForm
from .services.facilities import FacilityLookupError, find_nearby_facilities
from .services.prediction import (
    InputValidationError,
    PredictionResult,
    PredictionService,
)

web = Blueprint("web", __name__)

INVALID_MEASUREMENTS = (
    "Invalid measurements. Check all required values and allowed ranges."
)
DISCLAIMER = (
    "Educational demonstration only; this classification is not a medical "
    "diagnosis and cannot replace assessment by a qualified medical professional."
)


def _predict_limit() -> str:
    return current_app.config["PREDICT_RATE_LIMIT"]


@web.route("/", methods=["GET", "POST"])
@web.route("/home", methods=["GET", "POST"])
@limiter.limit(_predict_limit, methods=["POST"])
def home():
    service = _prediction_service()
    form = ServiceForm()
    prediction_result = None
    form_error = None
    if request.method == "POST":
        if form.validate_on_submit():
            try:
                result = service.predict(request.form)
            except InputValidationError:
                form_error = INVALID_MEASUREMENTS
            else:
                facilities, facility_message = _lookup_facilities(result)
                prediction_result = {
                    "is_malignant": result.predicted_label == "M",
                    "name": form.name.data,
                    "message": result.cautious_message,
                    "malignant_probability": result.malignant_probability,
                    "facilities": facilities,
                    "facility_message": facility_message,
                }
        else:
            form_error = "Please correct the highlighted form fields and try again."
    return render_template(
        "home.html",
        form=form,
        model_summary=service.public_summary,
        input_ranges=service.input_ranges,
        prediction_result=prediction_result,
        form_error=form_error,
    )


@web.post("/predict")
@limiter.limit(_predict_limit)
def predict():
    """Validate measurements and return an educational classification."""
    try:
        result = _prediction_service().predict(request.form)
    except InputValidationError:
        return jsonify(error=INVALID_MEASUREMENTS), 400

    facilities, facility_message = _lookup_facilities(result)
    return jsonify(
        prediction=result.display_label,
        predicted_class=result.predicted_label,
        malignant_probability=result.malignant_probability,
        confidence=result.confidence,
        message=result.cautious_message,
        disclaimer=DISCLAIMER,
        facilities=facilities,
        facility_message=facility_message,
    )


@web.get("/healthz")
@limiter.exempt
def healthz():
    """Report whether the model artifacts loaded; used by the host's probe."""
    if not isinstance(
        current_app.extensions.get("prediction_service"), PredictionService
    ):
        return jsonify(status="unavailable"), 503
    return jsonify(status="ok")


def _lookup_facilities(
    result: PredictionResult,
) -> tuple[list[dict[str, str]], str | None]:
    """Shared by the JSON and no-JavaScript paths; only runs for malignant results."""
    location_query = _location_query()
    if result.predicted_label != "M" or not location_query:
        return [], None
    try:
        facilities = find_nearby_facilities(
            location_query=location_query,
            api_key=current_app.config.get("GOOGLE_MAPS_API_KEY"),
            timeout=current_app.config["FACILITY_API_TIMEOUT"],
        )
    except FacilityLookupError as error:
        current_app.logger.warning("Facility lookup unavailable: %s", error.log_reason)
        return [], "Nearby facility recommendations are temporarily unavailable."
    if not facilities:
        return [], "No nearby facilities were returned for that location."
    return facilities, None


def _location_query() -> str:
    latitude = request.form.get("latitude", "").strip()
    longitude = request.form.get("longitude", "").strip()
    if latitude or longitude:
        try:
            lat = float(latitude)
            lng = float(longitude)
        except ValueError:
            return request.form.get("postalcode", "").strip()
        if (
            math.isfinite(lat)
            and math.isfinite(lng)
            and -90 <= lat <= 90
            and -180 <= lng <= 180
        ):
            return f"{lat:.6f},{lng:.6f}"
    return request.form.get("postalcode", "").strip()


def _prediction_service() -> PredictionService:
    service = current_app.extensions.get("prediction_service")
    if not isinstance(service, PredictionService):
        abort(503)
    return service
