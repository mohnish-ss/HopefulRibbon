"""Hopeful Ribbon Flask application factory."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from flask import Flask, jsonify, render_template, request
from flask_wtf.csrf import CSRFError
from werkzeug.middleware.proxy_fix import ProxyFix

from .config import Config
from .extensions import csrf, limiter
from .routes import web
from .services.prediction import ArtifactError, PredictionService

CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' https://fonts.googleapis.com",
        "font-src https://fonts.gstatic.com",
        "img-src 'self' data:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)


def create_app(config: dict[str, object] | None = None) -> Flask:
    """Create the Flask app and load the trained pipeline exactly once."""
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_object(Config)
    if config:
        app.config.update(config)

    _validate_secret_key(app)
    _configure_logging(app)
    proxies = int(app.config.get("TRUSTED_PROXY_COUNT", 0))
    if proxies > 0:
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=proxies, x_proto=proxies)
    csrf.init_app(app)
    limiter.init_app(app)

    try:
        app.extensions["prediction_service"] = PredictionService.load(
            app.config["MODEL_PATH"], app.config["MODEL_METADATA_PATH"]
        )
    except ArtifactError:
        if app.config.get("ARTIFACTS_REQUIRED", True):
            raise
        app.extensions["prediction_service"] = None

    app.register_blueprint(web)
    _register_error_handlers(app)
    _register_security_headers(app)

    @app.context_processor
    def inject_current_year():
        return {"current_year": datetime.now(UTC).year}

    return app


def _register_security_headers(app: Flask) -> None:
    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault(
            "Referrer-Policy", "strict-origin-when-cross-origin"
        )
        response.headers.setdefault(
            "Permissions-Policy", "geolocation=(self), camera=(), microphone=()"
        )
        if app.config.get("SESSION_COOKIE_SECURE"):
            response.headers.setdefault(
                "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
            )
        return response


def _validate_secret_key(app: Flask) -> None:
    if app.config.get("SECRET_KEY"):
        return
    if app.config.get("TESTING"):
        app.config["SECRET_KEY"] = "test-only-secret-key"
        return
    raise RuntimeError(
        "SECRET_KEY is required. Copy .env.example to .env and set a random value."
    )


def _configure_logging(app: Flask) -> None:
    level = logging.DEBUG if app.debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(CSRFError)
    def handle_csrf_error(error: CSRFError):
        if request.path == "/predict":
            return (
                jsonify(error="The form expired. Refresh the page and try again."),
                400,
            )
        return render_template("error.html", message="The form expired."), 400

    @app.errorhandler(429)
    def rate_limited(_error):
        message = "Too many requests. Please wait a moment and try again."
        if request.path == "/predict":
            return jsonify(error=message), 429
        return render_template("error.html", message=message), 429

    @app.errorhandler(503)
    def service_unavailable(_error):
        message = "The classifier is temporarily unavailable."
        if request.path == "/predict":
            return jsonify(error=message), 503
        return render_template("error.html", message=message), 503

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify(error="The submitted request is too large."), 413

    @app.errorhandler(500)
    def internal_error(error):
        app.logger.error(
            "Unhandled request error",
            exc_info=(type(error), error, error.__traceback__),
        )
        if request.path == "/predict":
            return jsonify(error="The request could not be completed."), 500
        return (
            render_template(
                "error.html", message="The request could not be completed."
            ),
            500,
        )
