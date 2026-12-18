"""JAX adapter.

Artifact: ``params.npz`` holding a pytree of parameters flattened with
``/``-joined key paths (the layout produced by ``flatten_params`` below), e.g.
``Dense_0/kernel``, ``Dense_0/bias``. Loaded with ``allow_pickle=False``.

``metadata.architecture``:
  * ``{"type": "logistic_regression"}`` params: ``weights`` (n,), ``bias`` ()
  * ``{"type": "mlp"}`` params in Flax linen style: ``Dense_0/kernel`` (in, out),
    ``Dense_0/bias`` (out,), ``Dense_1/...`; ReLU between Dense layers.
Inference runs as a jitted JAX function on CPU.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import ArtifactError, ModelAdapter


def flatten_params(params: Any) -> dict[str, np.ndarray]:
    """Flatten a nested dict pytree into {'a/b/c': array} for np.savez."""
    flat: dict[str, np.ndarray] = {}

    def rec(node: Any, prefix: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                rec(v, f"{prefix}/{k}" if prefix else str(k))
        else:
            flat[prefix] = np.asarray(node)

    rec(params, "")
    return flat


class JAXAdapter(ModelAdapter):
    framework = "jax"

    def load(self) -> None:
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ArtifactError("JAX artifact found but 'jax' is not installed") from exc
        self._jax, self._jnp = jax, jnp
        path = self.artifact_dir / self.metadata.get("artifact_file", "params.npz")
        if not path.exists():
            raise ArtifactError(f"artifact file not found: {path}")
        with np.load(path, allow_pickle=False) as data:
            params = {k: jnp.asarray(np.asarray(data[k]), dtype=jnp.float32) for k in data.files}
        arch = self.metadata.get("architecture") or {"type": "mlp"}
        kind = arch.get("type", "mlp") if isinstance(arch, dict) else str(arch)
        if kind == "logistic_regression":
            if "weights" not in params or "bias" not in params:
                raise ArtifactError(f"{path}: logistic_regression needs 'weights' and 'bias'")
            if int(params["weights"].shape[0]) != self.n_features:
                raise ArtifactError(f"{path}: weights length != n_features")

            def fwd(p, x):
                return x @ p["weights"] + p["bias"]

        elif kind == "mlp":
            idx = sorted({int(k.split("/")[0].split("_")[1]) for k in params if k.startswith("Dense_")})
            if not idx:
                raise ArtifactError(f"{path}: mlp params must contain Dense_<i>/kernel arrays")
            names = [f"Dense_{i}" for i in idx]
            for n in names:
                if f"{n}/kernel" not in params or f"{n}/bias" not in params:
                    raise ArtifactError(f"{path}: missing kernel/bias for {n}")
            if int(params[f"{names[0]}/kernel"].shape[0]) != self.n_features:
                raise ArtifactError(f"{path}: first layer input dim mismatch")

            def fwd(p, x):
                h = x
                for j, n in enumerate(names):
                    h = h @ p[f"{n}/kernel"] + p[f"{n}/bias"]
                    if j < len(names) - 1:
                        h = jax.nn.relu(h)
                return h

        else:
            raise ArtifactError(f"unsupported jax architecture: {kind}")
        self.params = params
        self._forward = jax.jit(fwd)
        out = np.asarray(self._forward(params, jnp.zeros((2, self.n_features), dtype=jnp.float32)))
        if out.reshape(2, -1).shape[1] != 1:
            raise ArtifactError(f"{path}: expected a single logit per row for binary classification")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        jnp = self._jnp
        Xp = self.preprocess(X).astype(np.float32)
        logits = self._forward(self.params, jnp.asarray(Xp)).reshape(-1)
        return np.asarray(self._jax.nn.sigmoid(logits)).astype(np.float64)
