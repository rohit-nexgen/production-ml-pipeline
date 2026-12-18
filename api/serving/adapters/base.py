"""Model adapter interface.

Every artifact type (PyTorch, JAX, NumPy) is wrapped in a ``ModelAdapter`` that
exposes the same methods, so the API layer does not care which framework
produced the model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np


class ArtifactError(Exception):
    """Raised when an artifact cannot be loaded (missing files, bad format, framework unavailable)."""


class ModelAdapter(ABC):
    framework: str = "unknown"

    def __init__(self, artifact_dir: Path, metadata: dict[str, Any]) -> None:
        self.artifact_dir = artifact_dir
        self.metadata = metadata
        self.name: str = str(metadata["name"])
        self.version: str = str(metadata["version"])
        inputs = metadata.get("inputs", {}) or {}
        self.feature_names: list[str] = list(inputs.get("feature_names") or [])
        self.n_features: int = int(inputs.get("n_features") or len(self.feature_names))
        if self.n_features <= 0:
            raise ArtifactError(f"{artifact_dir}: metadata must declare inputs.n_features or inputs.feature_names")
        if self.feature_names and len(self.feature_names) != self.n_features:
            raise ArtifactError(f"{artifact_dir}: feature_names length does not match n_features")
        self.classes: list[str] = [str(c) for c in (metadata.get("classes") or ["negative", "positive"])]
        self.threshold: float = float(metadata.get("threshold", 0.5))
        pre = metadata.get("preprocessing") or {}
        mean = pre.get("mean")
        std = pre.get("std")
        self._mean = np.asarray(mean, dtype=np.float64) if mean is not None else None
        self._std = np.asarray(std, dtype=np.float64) if std is not None else None
        for arr, label in ((self._mean, "mean"), (self._std, "std")):
            if arr is not None and arr.shape != (self.n_features,):
                raise ArtifactError(f"{artifact_dir}: preprocessing.{label} must have {self.n_features} values")
        if self._std is not None and np.any(self._std == 0):
            raise ArtifactError(f"{artifact_dir}: preprocessing.std contains zero")

    @abstractmethod
    def load(self) -> None:
        """Load weights into memory. Called once at startup."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return P(positive class) for each row of raw features X, shape (n, n_features)."""

    def preprocess(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        if self._mean is not None:
            X = X - self._mean
        if self._std is not None:
            X = X / self._std
        return X

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "framework": self.framework,
            "framework_version": self.metadata.get("framework_version"),
            "task": self.metadata.get("task", "binary_classification"),
            "description": self.metadata.get("description"),
            "n_features": self.n_features,
            "feature_names": self.feature_names,
            "classes": self.classes,
            "threshold": self.threshold,
            "metrics": self.metadata.get("metrics") or {},
            "trained_at": self.metadata.get("trained_at"),
        }


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out
