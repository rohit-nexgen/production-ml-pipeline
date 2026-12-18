"""Pydantic request/response models."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def _strict_number(v: Any) -> Any:
    # Reject strings ("1.0"), booleans and nulls; accept JSON ints and floats only.
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError("must be a number (int or float), not a string, boolean or null")
    if isinstance(v, float) and not math.isfinite(v):
        raise ValueError("must be a finite number")
    if isinstance(v, int) and abs(v) > 1e15:
        raise ValueError("number out of supported range")
    return v


Feature = Annotated[float, BeforeValidator(_strict_number)]
FeatureVector = Annotated[list[Feature], Field(min_length=1, max_length=1024)]

_SELECTOR_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]*$"


class _ModelSelector(BaseModel):
    model_name: str | None = Field(default=None, max_length=64, pattern=_SELECTOR_PATTERN,
                                   description="Model name; defaults to the service default model.")
    model_version: str | None = Field(default=None, max_length=64, pattern=_SELECTOR_PATTERN,
                                      description="Model version; defaults to the latest/default version.")


class PredictRequest(_ModelSelector):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {"features": [0.4, -1.2, 0.3, 1.1]}
    })

    features: FeatureVector = Field(description="Feature values in the order given by the model metadata.")


class BatchPredictRequest(_ModelSelector):
    model_config = ConfigDict(extra="forbid", json_schema_extra={
        "example": {"instances": [[0.4, -1.2, 0.3, 1.1], [-0.5, 0.8, -1.0, 0.2]]}
    })

    instances: list[FeatureVector] = Field(min_length=1, description="One feature vector per instance.")


class ModelRef(BaseModel):
    name: str
    version: str
    framework: str


class Prediction(BaseModel):
    label: str
    predicted_class: int
    probability: float = Field(description="Probability of the positive class.")
    probabilities: dict[str, float]


class PredictResponse(BaseModel):
    model: ModelRef
    prediction: Prediction


class BatchPredictResponse(BaseModel):
    model: ModelRef
    count: int
    predictions: list[Prediction]


class ModelMetadata(BaseModel):
    name: str
    version: str
    framework: str
    framework_version: str | None = None
    task: str
    description: str | None = None
    n_features: int
    feature_names: list[str]
    classes: list[str]
    threshold: float
    metrics: dict[str, Any]
    trained_at: str | None = None
    is_default: bool = False


class ModelSummary(BaseModel):
    name: str
    version: str
    framework: str
    metrics: dict[str, Any]
    is_default: bool


class ModelListResponse(BaseModel):
    count: int
    default: ModelRef | None
    models: list[ModelSummary]


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    models_loaded: int


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Any | None = None


class ErrorResponse(BaseModel):
    error: ErrorDetail
