"""NumPy adapter: logistic regression or MLP weights stored in an .npz file.

Also serves as a dependency-free fallback format. Expected arrays:
  logistic_regression: ``weights`` (n_features,), ``bias`` scalar
  mlp: ``W0``, ``b0``, ``W1``, ``b1``, ... with ReLU on hidden layers
"""

from __future__ import annotations

import numpy as np

from .base import ArtifactError, ModelAdapter, sigmoid


class NumpyAdapter(ModelAdapter):
    framework = "numpy"

    def load(self) -> None:
        fname = self.metadata.get("artifact_file", "model.npz")
        path = self.artifact_dir / fname
        if not path.exists():
            raise ArtifactError(f"artifact file not found: {path}")
        arch = self.metadata.get("architecture", "logistic_regression")
        if isinstance(arch, dict):
            arch = arch.get("type", "logistic_regression")
        with np.load(path, allow_pickle=False) as data:
            arrays = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
        self.arch = arch
        if arch == "logistic_regression":
            if "weights" not in arrays or "bias" not in arrays:
                raise ArtifactError(f"{path}: logistic_regression needs 'weights' and 'bias'")
            self.w = arrays["weights"].reshape(-1)
            self.b = float(arrays["bias"].reshape(-1)[0])
            if self.w.shape[0] != self.n_features:
                raise ArtifactError(f"{path}: weights length {self.w.shape[0]} != n_features {self.n_features}")
        elif arch == "mlp":
            layers = []
            i = 0
            while f"W{i}" in arrays:
                if f"b{i}" not in arrays:
                    raise ArtifactError(f"{path}: missing b{i}")
                layers.append((arrays[f"W{i}"], arrays[f"b{i}"].reshape(-1)))
                i += 1
            if not layers:
                raise ArtifactError(f"{path}: mlp needs W0/b0 ... arrays")
            if layers[0][0].shape[0] != self.n_features:
                raise ArtifactError(f"{path}: first layer input dim mismatch")
            self.layers = layers
        else:
            raise ArtifactError(f"unsupported numpy architecture: {arch}")

    def _logits(self, X: np.ndarray) -> np.ndarray:
        if self.arch == "logistic_regression":
            return X @ self.w + self.b
        h = X
        for idx, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if idx < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h.reshape(len(X), -1)[:, 0]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self._logits(self.preprocess(X)))
