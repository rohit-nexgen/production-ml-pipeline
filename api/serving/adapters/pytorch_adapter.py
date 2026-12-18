"""PyTorch adapter.

Supported artifact formats (``metadata.format``):
  * ``exported_program`` (default): a ``torch.export`` program saved with
    ``torch.export.save`` (.pt2). It must map a float32 tensor (n, n_features)
    to logits of shape (n,) or (n, 1); export with a dynamic batch dimension.
  * ``torchscript``: a TorchScript module (``torch.jit.save``), only on torch
    versions that still ship ``torch.jit.load`` (removed in torch 2.16).
  * ``state_dict``: weights saved with ``torch.save(model.state_dict(), ...)`` for
    an MLP of Linear + ReLU layers. ``metadata.architecture`` must give
    ``hidden_dims`` (e.g. [16]); layer names may be given via
    ``architecture.layer_prefixes`` if the training code used different names.
"""

from __future__ import annotations

import numpy as np

from .base import ArtifactError, ModelAdapter, sigmoid


class PyTorchAdapter(ModelAdapter):
    framework = "pytorch"

    def load(self) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ArtifactError("PyTorch artifact found but 'torch' is not installed") from exc
        self._torch = torch
        fmt = self.metadata.get("format", "exported_program")
        default_file = {"exported_program": "model.pt2", "state_dict": "state_dict.pt"}.get(fmt, "model.pt")
        path = self.artifact_dir / self.metadata.get("artifact_file", default_file)
        if not path.exists():
            raise ArtifactError(f"artifact file not found: {path}")
        if fmt == "exported_program":
            try:
                self.model = torch.export.load(str(path)).module()
            except Exception as exc:
                raise ArtifactError(f"{path}: could not load exported program: {exc}") from exc
        elif fmt == "torchscript":
            if not hasattr(torch.jit, "load"):
                raise ArtifactError("torchscript artifacts need an older torch with torch.jit.load; re-export with torch.export")
            self.model = torch.jit.load(str(path), map_location="cpu")
        elif fmt == "state_dict":
            self.model = self._build_from_state_dict(path)
        else:
            raise ArtifactError(f"unsupported pytorch format: {fmt}")
        try:
            self.model.eval()
        except Exception:
            # torch.export modules reject .eval(); they keep the mode they were exported in.
            pass
        # fail fast if the artifact does not accept the declared input shape
        with torch.inference_mode():
            out = self.model(torch.zeros(2, self.n_features, dtype=torch.float32))
        if int(np.asarray(out.detach() if hasattr(out, "detach") else out).reshape(2, -1).shape[1]) != 1:
            raise ArtifactError(f"{path}: expected a single logit per row for binary classification")

    def _build_from_state_dict(self, path):
        torch = self._torch
        from torch import nn

        arch = self.metadata.get("architecture") or {}
        if not isinstance(arch, dict):
            arch = {}
        hidden = [int(h) for h in arch.get("hidden_dims", [])]
        dims = [self.n_features, *hidden, 1]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        model = nn.Sequential(*layers)
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        prefixes = arch.get("layer_prefixes")
        if prefixes:
            remapped = {}
            linear_idx = [i for i, m in enumerate(model) if isinstance(m, nn.Linear)]
            if len(prefixes) != len(linear_idx):
                raise ArtifactError(f"{path}: layer_prefixes count does not match hidden_dims")
            for prefix, idx in zip(prefixes, linear_idx):
                remapped[f"{idx}.weight"] = state[f"{prefix}.weight"]
                remapped[f"{idx}.bias"] = state[f"{prefix}.bias"]
            state = remapped
        try:
            model.load_state_dict(state)
        except RuntimeError as exc:
            raise ArtifactError(f"{path}: state_dict does not match declared architecture: {exc}") from exc
        return model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        torch = self._torch
        Xp = self.preprocess(X).astype(np.float32)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(Xp)).reshape(-1).cpu().numpy()
        return sigmoid(logits)
