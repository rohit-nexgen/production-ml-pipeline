"""FastAPI application: health, model metadata, prediction, auth and rate limiting.

Run with:  uvicorn serving.app:app --app-dir api --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import logging
import math
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, Query, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import __version__
from .auth import APIKeyStore
from .config import Settings
from .rate_limit import RateLimitResult, SlidingWindowLimiter
from .registry import ModelNotFound, ModelRegistry
from .schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ErrorResponse,
    HealthResponse,
    ModelListResponse,
    ModelMetadata,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
)

logger = logging.getLogger("serving.app")


class APIError(Exception):
    def __init__(self, status_code: int, code: str, message: str, details: Any = None,
                 headers: dict[str, str] | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers or {}


def error_response(status_code: int, code: str, message: str, details: Any = None,
                   headers: dict[str, str] | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status_code, content=body, headers=headers)


_STATUS_CODES = {
    400: "bad_request",
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
    422: "validation_error",
    429: "rate_limited",
    500: "internal_error",
    503: "not_ready",
}

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Missing or invalid API key"},
    404: {"model": ErrorResponse, "description": "Model or route not found"},
    422: {"model": ErrorResponse, "description": "Invalid request body or features"},
    429: {"model": ErrorResponse, "description": "Rate limit exceeded (see Retry-After header)"},
    503: {"model": ErrorResponse, "description": "No model loaded"},
}


def _json_safe(obj: Any) -> Any:
    """Make pydantic error details JSON-serialisable (e.g. exception ctx, NaN inputs)."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    api_key_header = APIKeyHeader(name=settings.api_key_header, auto_error=False,
                                  description="Local demo API key.")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        registry = ModelRegistry(settings.resolved_model_dirs(), settings.default_model, settings.default_version)
        registry.load_all()  # load once at startup
        app.state.registry = registry
        app.state.key_store = APIKeyStore.load(settings.api_keys, settings.resolved_keys_file())
        logger.info("Startup complete: %d model(s) loaded, %d API key(s) configured",
                    len(registry.list()), len(app.state.key_store))
        yield

    app = FastAPI(
        title="Production ML Pipeline - Model Serving API",
        version=__version__,
        description=(
            "Serves binary-classification models exported by PyTorch or JAX training code "
            "(NumPy fallback supported). Protected endpoints require the `X-API-Key` header."
        ),
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.ip_limiter = SlidingWindowLimiter(settings.rate_limit_per_ip, settings.rate_limit_window_seconds, "ip")
    app.state.key_limiter = SlidingWindowLimiter(settings.rate_limit_per_key, settings.rate_limit_window_seconds, "api_key")

    # ---------------- error handlers ----------------
    @app.exception_handler(APIError)
    async def _api_error(_: Request, exc: APIError):
        return error_response(exc.status_code, exc.code, exc.message, exc.details, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError):
        details = [
            {"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
            for e in exc.errors()
        ]
        return error_response(422, "validation_error", "Request validation failed", _json_safe(details))

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException):
        code = _STATUS_CODES.get(exc.status_code, "http_error")
        return error_response(exc.status_code, code, str(exc.detail), headers=getattr(exc, "headers", None))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception):
        logger.exception("Unhandled error: %s", exc)
        return error_response(500, "internal_error", "Internal server error")

    # ---------------- rate limiting helpers ----------------
    def _client_ip(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def _enforce(result: RateLimitResult) -> None:
        if not result.allowed:
            raise APIError(
                429, "rate_limited",
                f"Rate limit exceeded for {result.scope.replace('_', ' ')}",
                {"scope": result.scope, "limit": result.limit,
                 "window_seconds": settings.rate_limit_window_seconds},
                headers={"Retry-After": str(result.retry_after)},
            )

    async def limit_ip(request: Request) -> None:
        """Per-IP limit, applied to every request including unauthenticated ones."""
        if settings.rate_limit_enabled:
            _enforce(request.app.state.ip_limiter.check(_client_ip(request)))

    async def require_api_key(request: Request, api_key: str | None = Security(api_key_header)) -> str:
        store: APIKeyStore = request.app.state.key_store
        if not store.verify(api_key):
            raise APIError(401, "unauthorized", f"Missing or invalid API key ({settings.api_key_header} header)",
                           headers={"WWW-Authenticate": "ApiKey"})
        assert api_key is not None
        if settings.rate_limit_enabled:
            _enforce(request.app.state.key_limiter.check(APIKeyStore.fingerprint(api_key)))
        return APIKeyStore.fingerprint(api_key)

    protected = [Depends(limit_ip), Depends(require_api_key)]

    # ---------------- helpers ----------------
    def _registry(request: Request) -> ModelRegistry:
        return request.app.state.registry

    def _resolve(request: Request, name: str | None, version: str | None):
        reg = _registry(request)
        if not reg.ready:
            raise APIError(503, "not_ready", "No model is loaded")
        try:
            return reg.get(name, version)
        except ModelNotFound as exc:
            raise APIError(404, "model_not_found", str(exc)) from exc

    def _check_rows(model, rows: list[list[float]]) -> np.ndarray:
        problems = []
        for i, row in enumerate(rows):
            if len(row) != model.n_features:
                problems.append({"index": i, "msg": f"expected {model.n_features} features, got {len(row)}"})
        if problems:
            expected = {"n_features": model.n_features, "feature_names": model.feature_names}
            raise APIError(422, "validation_error", "Feature vector length does not match the model",
                           {"problems": problems, "expected": expected})
        return np.asarray(rows, dtype=np.float64)

    def _predict(model, X: np.ndarray) -> list[dict[str, Any]]:
        probs = np.asarray(model.predict_proba(X), dtype=np.float64).reshape(-1)
        if probs.shape[0] != X.shape[0] or not np.all(np.isfinite(probs)):
            raise APIError(500, "inference_error", "Model returned invalid output")
        neg, pos = (model.classes + ["negative", "positive"])[:2]
        out = []
        for p in probs:
            p = float(min(max(p, 0.0), 1.0))
            cls = int(p >= model.threshold)
            out.append({
                "label": pos if cls == 1 else neg,
                "predicted_class": cls,
                "probability": round(p, 6),
                "probabilities": {neg: round(1.0 - p, 6), pos: round(p, 6)},
            })
        return out

    def _ref(model) -> dict[str, str]:
        return {"name": model.name, "version": model.version, "framework": model.framework}

    # ---------------- routes ----------------
    @app.get("/health", response_model=HealthResponse, tags=["health"], dependencies=[Depends(limit_ip)],
             summary="Liveness: the process is up")
    async def health():
        return {"status": "ok"}

    @app.get("/ready", response_model=ReadyResponse, tags=["health"], dependencies=[Depends(limit_ip)],
             responses={503: {"model": ReadyResponse, "description": "No model loaded"}},
             summary="Readiness: 200 only when at least one model is loaded")
    async def ready(request: Request):
        reg = _registry(request)
        n = len(reg.list())
        if not reg.ready:
            return JSONResponse(status_code=503, content={"status": "not_ready", "models_loaded": 0})
        return {"status": "ready", "models_loaded": n}

    @app.get("/v1/models", response_model=ModelListResponse, tags=["models"], dependencies=protected,
             responses=ERROR_RESPONSES, summary="List available model versions")
    async def list_models(request: Request):
        reg = _registry(request)
        items = reg.list()
        default = None
        if reg.default_key is not None:
            default = _ref(reg.get())
        return {"count": len(items), "default": default, "models": items}

    @app.get("/v1/models/metadata", response_model=ModelMetadata, tags=["models"], dependencies=protected,
             responses=ERROR_RESPONSES, summary="Metadata for the default model or a selected name/version")
    async def model_metadata(
        request: Request,
        model_name: str | None = Query(default=None, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"),
        model_version: str | None = Query(default=None, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$"),
    ):
        model = _resolve(request, model_name, model_version)
        info = model.describe()
        info["is_default"] = (model.name, model.version) == _registry(request).default_key
        return info

    @app.get("/v1/models/{model_name}/{model_version}", response_model=ModelMetadata, tags=["models"],
             dependencies=protected, responses=ERROR_RESPONSES, summary="Metadata for a specific model version")
    async def model_version_metadata(request: Request, model_name: str, model_version: str):
        model = _resolve(request, model_name, model_version)
        if (model.name, model.version) != (model_name, model_version):
            raise APIError(404, "model_not_found", f"model {model_name}@{model_version} not found")
        info = model.describe()
        info["is_default"] = (model.name, model.version) == _registry(request).default_key
        return info

    @app.post("/v1/predict", response_model=PredictResponse, tags=["prediction"], dependencies=protected,
              responses=ERROR_RESPONSES, summary="Predict a single instance")
    async def predict(request: Request, body: PredictRequest):
        model = _resolve(request, body.model_name, body.model_version)
        X = _check_rows(model, [body.features])
        return {"model": _ref(model), "prediction": _predict(model, X)[0]}

    @app.post("/v1/predict/batch", response_model=BatchPredictResponse, tags=["prediction"],
              dependencies=protected, responses=ERROR_RESPONSES,
              summary="Predict a batch of instances (size limited)")
    async def predict_batch(request: Request, body: BatchPredictRequest):
        if len(body.instances) > settings.max_batch_size:
            raise APIError(422, "batch_too_large",
                           f"Batch size {len(body.instances)} exceeds the limit of {settings.max_batch_size}",
                           {"max_batch_size": settings.max_batch_size, "received": len(body.instances)})
        model = _resolve(request, body.model_name, body.model_version)
        X = _check_rows(model, body.instances)
        preds = _predict(model, X)
        return {"model": _ref(model), "count": len(preds), "predictions": preds}

    return app


app = create_app()
