"""Adapter registry mapping ``metadata.framework`` to a loader."""

from __future__ import annotations

from .base import ArtifactError, ModelAdapter
from .jax_adapter import JAXAdapter
from .numpy_adapter import NumpyAdapter
from .pytorch_adapter import PyTorchAdapter

ADAPTERS: dict[str, type[ModelAdapter]] = {
    "pytorch": PyTorchAdapter,
    "torch": PyTorchAdapter,
    "jax": JAXAdapter,
    "numpy": NumpyAdapter,
}

__all__ = ["ADAPTERS", "ArtifactError", "ModelAdapter", "NumpyAdapter", "PyTorchAdapter", "JAXAdapter"]
