"""Discovers and loads model artifacts once at startup.

Artifact layout (one directory per model version)::

    <model_dir>/<name>/<version>/metadata.json
    <model_dir>/<name>/<version>/<artifact file>

``metadata.json`` must contain ``name``, ``version`` and ``framework``
(``pytorch``, ``jax`` or ``numpy``). See api/README.md for the full contract.
A directory that fails to load is recorded and skipped, so one broken export
does not take the service down; readiness requires at least one loaded model.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from pathlib import Path
from typing import Any

from .adapters import ADAPTERS, ArtifactError, ModelAdapter

logger = logging.getLogger("serving.registry")

_SAFE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _version_key(v: str) -> tuple:
    parts = re.split(r"[._-]", v.lstrip("v"))
    return tuple((0, int(p)) if p.isdigit() else (1, p) for p in parts)


class ModelNotFound(Exception):
    pass


class ModelRegistry:
    def __init__(self, model_dirs: list[Path], default_model: str = "", default_version: str = "") -> None:
        self.model_dirs = model_dirs
        self._requested_default = (default_model, default_version)
        self._models: dict[tuple[str, str], ModelAdapter] = {}
        self._sources: dict[tuple[str, str], str] = {}
        self.failures: list[dict[str, str]] = []
        self._default: tuple[str, str] | None = None
        self._loaded = False
        self._lock = threading.Lock()

    # ---------- discovery / loading ----------
    def _candidates(self) -> list[Path]:
        found: list[Path] = []
        for root in self.model_dirs:
            if not root.is_dir():
                continue
            for meta in sorted(root.glob("*/*/metadata.json")):
                found.append(meta.parent)
            # also allow <model_dir>/<version_dir>/metadata.json
            for meta in sorted(root.glob("*/metadata.json")):
                found.append(meta.parent)
        return found

    def load_all(self) -> None:
        with self._lock:
            self._models.clear()
            self._sources.clear()
            self.failures.clear()
            marked_default: tuple[str, str] | None = None
            for d in self._candidates():
                try:
                    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
                    if not isinstance(meta, dict):
                        raise ArtifactError("metadata.json must be a JSON object")
                    for field in ("name", "version", "framework"):
                        if field not in meta:
                            raise ArtifactError(f"metadata.json missing '{field}'")
                    name, version = str(meta["name"]), str(meta["version"])
                    if not _SAFE.match(name) or not _SAFE.match(version):
                        raise ArtifactError("name/version contain unsupported characters")
                    fw = str(meta["framework"]).lower()
                    if fw not in ADAPTERS:
                        raise ArtifactError(f"unknown framework '{fw}'")
                    key = (name, version)
                    if key in self._models:
                        logger.info("Skipping duplicate %s@%s in %s (already loaded from %s)", name, version, d, self._sources[key])
                        continue
                    adapter = ADAPTERS[fw](d, meta)
                    adapter.load()
                except Exception as exc:  # record and continue
                    logger.warning("Could not load artifact %s: %s", d, exc)
                    self.failures.append({"path": str(d), "error": str(exc)})
                    continue
                self._models[key] = adapter
                self._sources[key] = str(d)
                if meta.get("default") is True and marked_default is None:
                    marked_default = key
                logger.info("Loaded %s@%s (%s) from %s", name, version, adapter.framework, d)
            self._default = self._choose_default(marked_default)
            self._loaded = True

    def _choose_default(self, marked: tuple[str, str] | None) -> tuple[str, str] | None:
        if not self._models:
            return None
        req_name, req_version = self._requested_default
        if req_name or req_version:
            matches = [k for k in self._models if (not req_name or k[0] == req_name) and (not req_version or k[1] == req_version)]
            if matches:
                return sorted(matches, key=lambda k: _version_key(k[1]))[-1]
            logger.warning("Configured default model %s@%s not found; falling back", req_name, req_version)
        if marked is not None:
            return marked
        return sorted(self._models, key=lambda k: (k[0], _version_key(k[1])))[-1]

    # ---------- queries ----------
    @property
    def ready(self) -> bool:
        return self._loaded and bool(self._models)

    def list(self) -> list[dict[str, Any]]:
        items = []
        for key in sorted(self._models, key=lambda k: (k[0], _version_key(k[1]))):
            m = self._models[key]
            items.append({
                "name": m.name,
                "version": m.version,
                "framework": m.framework,
                "metrics": m.metadata.get("metrics") or {},
                "is_default": key == self._default,
            })
        return items

    @property
    def default_key(self) -> tuple[str, str] | None:
        return self._default

    def get(self, name: str | None = None, version: str | None = None) -> ModelAdapter:
        if not self._models or self._default is None:
            raise ModelNotFound("no models loaded")
        if name is None and version is None:
            return self._models[self._default]
        if name is None:
            # version only: search across all model names
            matches = [k for k in self._models if k[1] == version]
            if not matches:
                raise ModelNotFound(f"no model with version {version} found")
            names = sorted({k[0] for k in matches})
            if len(names) > 1:
                preferred = [k for k in matches if k[0] == self._default[0]]
                if len(preferred) == 1:
                    return self._models[preferred[0]]
                raise ModelNotFound(
                    f"version {version} is ambiguous across models {names}; specify model_name")
            return self._models[matches[0]]
        matches = [k for k in self._models if k[0] == name and (version is None or k[1] == version)]
        if not matches:
            raise ModelNotFound(f"model {name}@{version or 'latest'} not found")
        best = sorted(matches, key=lambda k: _version_key(k[1]))[-1]
        return self._models[best]

    def source(self, name: str, version: str) -> str | None:
        return self._sources.get((name, version))
