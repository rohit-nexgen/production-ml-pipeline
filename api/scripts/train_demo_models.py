#!/usr/bin/env python3
"""Train demo binary classifiers and export serving artifacts.

This stands in for the project's training code until that lands. It writes
artifacts in the layout the serving layer discovers::

    api/models/<name>/<version>/metadata.json + artifact

Tasks (both use DataForge's synthetic datasets under data/synthetic when present):

  machine failure (primary, 22 encoded features) - data/synthetic/encoded_for_serving/
  * machine-failure-classifier 1.0.0 - PyTorch MLP, torch.export .pt2   (default)
  * machine-failure-classifier 1.1.0 - JAX MLP (Flax-style names), params.npz
  * machine-failure-baseline   1.0.0 - NumPy logistic regression, model.npz

  churn (4 features) - data/synthetic/churn_serving_contract/
  * churn-classifier 1.0.0 - PyTorch MLP (.pt2)
  * churn-classifier 1.1.0 - JAX MLP (params.npz)
  * churn-baseline   1.0.0 - NumPy logistic regression

Protocol: preprocessing (mean/std) is fit on the train split only, the decision
threshold is tuned on the validation split (best F1), and metrics are reported on
the held-out test split. Requests send RAW feature values; the serving adapters
apply the stored preprocessing.

If the datasets are missing, the churn models fall back to internally generated
synthetic data.

Usage:  python api/scripts/train_demo_models.py [--out api/models]
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

API_DIR = Path(__file__).resolve().parent.parent
DATA = API_DIR.parent / "data" / "synthetic"
SEED = 42
CHURN_FEATURES = ["tenure_months", "monthly_spend", "support_tickets", "usage_trend"]


def read_csv_xy(path: Path, features: list[str], label: str):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    X = np.array([[float(r[c]) for c in features] for r in rows], dtype=np.float64)
    y = np.array([float(r[label]) for r in rows], dtype=np.float64)
    return X, y


def load_machine_failure():
    d = DATA / "encoded_for_serving"
    contract = json.loads((d / "serving_feature_contract.json").read_text())
    feats = contract["feature_names"]
    label = contract["label"]["column"]
    splits = {s: read_csv_xy(d / f"{s}_encoded.csv", feats, label) for s in ("train", "validation", "test")}
    classes = [contract["label"]["0"], contract["label"]["1"]]
    return splits, feats, classes, "data/synthetic/encoded_for_serving (synthetic machine failure, one-hot encoded)"


def load_churn():
    d = DATA / "churn_serving_contract"
    if (d / "train.csv").exists():
        splits = {s: read_csv_xy(d / f"{s}.csv", CHURN_FEATURES, "churned") for s in ("train", "validation", "test")}
        return splits, CHURN_FEATURES, ["retained", "churned"], "data/synthetic/churn_serving_contract (synthetic churn)"
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(5000, 4))
    logits = -0.3 - 1.4 * X[:, 0] + 0.6 * X[:, 1] + 1.1 * X[:, 2] - 0.9 * X[:, 3] + 0.8 * X[:, 0] * X[:, 2]
    y = (rng.random(5000) < 1 / (1 + np.exp(-logits))).astype(np.float64)
    splits = {"train": (X[:3500], y[:3500]), "validation": (X[3500:4250], y[3500:4250]), "test": (X[4250:], y[4250:])}
    return splits, CHURN_FEATURES, ["retained", "churned"], "internal synthetic fallback (seed 42)"


def prf(y, p, t):
    pred = (p >= t).astype(np.float64)
    tp = float(((pred == 1) & (y == 1)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return float((pred == y).mean()), prec, rec, f1


def tune_threshold(y, p) -> float:
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        f1 = prf(y, p, t)[3]
        if f1 > best_f1 + 1e-12:
            best_t, best_f1 = float(t), f1
    return round(best_t, 2)


def test_metrics(y, p, t) -> dict:
    eps = 1e-12
    acc, prec, rec, f1 = prf(y, p, t)
    acc05 = prf(y, p, 0.5)[0]
    order = np.argsort(p)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    n_pos, n_neg = float((y == 1).sum()), float((y == 0).sum())
    auc = float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
    logloss = float(-(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)).mean())
    out = {"accuracy": acc, "accuracy_at_0.5": acc05, "precision": prec, "recall": rec, "f1": f1,
           "roc_auc": auc, "log_loss": logloss}
    out = {k: round(v, 4) for k, v in out.items()}
    out["eval_split"] = "test"
    out["eval_samples"] = int(len(y))
    out["positive_rate"] = round(float(y.mean()), 4)
    return out


def write_meta(d: Path, meta: dict) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def base_metadata(name, version, framework, fw_version, description, feats, classes, mean, std, threshold,
                 metrics, dataset, **extra):
    meta = {
        "name": name,
        "version": version,
        "framework": framework,
        "framework_version": fw_version,
        "task": "binary_classification",
        "description": description,
        "inputs": {"n_features": len(feats), "feature_names": list(feats)},
        "classes": list(classes),
        "threshold": threshold,
        "preprocessing": {"mean": [round(float(v), 6) for v in mean], "std": [round(float(v), 6) for v in std]},
        "metrics": metrics,
        "dataset": dataset,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    meta.update(extra)
    return meta


class Task:
    def __init__(self, prefix, splits, feats, classes, dataset, default_framework=None):
        self.prefix, self.splits, self.feats, self.classes, self.dataset = prefix, splits, feats, classes, dataset
        self.default_framework = default_framework
        Xtr = splits["train"][0]
        self.mean = Xtr.mean(axis=0)
        std = Xtr.std(axis=0)
        self.std = np.where(std == 0, 1.0, std)

    def norm(self, X):
        return (X - self.mean) / self.std

    @property
    def n(self):
        return len(self.feats)

    def finish(self, d, name, version, fw, fw_version, desc, predict, **extra):
        Xv, yv = self.splits["validation"]
        t = tune_threshold(yv, predict(Xv))
        Xte, yte = self.splits["test"]
        m = test_metrics(yte, predict(Xte), t)
        meta = base_metadata(name, version, fw, fw_version, desc, self.feats, self.classes, self.mean, self.std,
                             t, m, self.dataset, **extra)
        if self.default_framework == fw and version == "1.0.0":
            meta["default"] = True
        write_meta(d, meta)
        print(f"{name} {version} ({fw}): threshold={t} test={m}")
        return d


def train_numpy(task: Task, out: Path):
    Xtr, ytr = task.splits["train"]
    Xn = task.norm(Xtr)
    w, b = np.zeros(task.n), 0.0
    # class weighting helps the imbalanced machine-failure task
    pos_w = (len(ytr) - ytr.sum()) / max(ytr.sum(), 1.0)
    sw = np.where(ytr == 1, pos_w, 1.0)
    lr, lam = 0.1, 1e-3
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(Xn @ w + b)))
        g = sw * (p - ytr)
        w -= lr * ((Xn.T @ g) / sw.sum() + lam * w)
        b -= lr * g.sum() / sw.sum()
    d = out / f"{task.prefix}-baseline" / "1.0.0"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "model.npz", weights=w, bias=np.asarray(b))
    predict = lambda X: 1 / (1 + np.exp(-(task.norm(X) @ w + b)))
    return task.finish(d, f"{task.prefix}-baseline", "1.0.0", "numpy", np.__version__,
                       "Logistic regression baseline trained with NumPy gradient descent (class-weighted).",
                       predict, architecture="logistic_regression", artifact_file="model.npz")


def train_torch(task: Task, out: Path):
    import torch
    from torch import nn

    torch.manual_seed(SEED)
    Xtr, ytr = task.splits["train"]
    Xn = torch.tensor(task.norm(Xtr), dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.float32).unsqueeze(1)
    h1, h2 = (32, 16) if task.n > 8 else (16, 8)
    model = nn.Sequential(nn.Linear(task.n, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1))
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    pos_w = torch.tensor([(len(ytr) - ytr.sum()) / max(ytr.sum(), 1.0)], dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    g = torch.Generator().manual_seed(SEED)
    for _ in range(200):
        perm = torch.randperm(len(yt), generator=g)
        for i in range(0, len(yt), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            loss_fn(model(Xn[idx]), yt[idx]).backward()
            opt.step()
    model.eval()

    def predict(X):
        with torch.inference_mode():
            return torch.sigmoid(model(torch.tensor(task.norm(X), dtype=torch.float32))).squeeze(1).numpy().astype(np.float64)

    d = out / f"{task.prefix}-classifier" / "1.0.0"
    d.mkdir(parents=True, exist_ok=True)
    batch = torch.export.Dim("batch", min=1)
    exported = torch.export.export(model, (torch.zeros(2, task.n),), dynamic_shapes=({0: batch},))
    torch.export.save(exported, str(d / "model.pt2"))
    torch.save(model.state_dict(), str(d / "state_dict.pt"))
    return task.finish(d, f"{task.prefix}-classifier", "1.0.0", "pytorch", torch.__version__,
                       f"MLP ({task.n}-{h1}-{h2}-1) trained with PyTorch and saved with torch.export.",
                       predict, format="exported_program", artifact_file="model.pt2",
                       architecture={"type": "mlp", "hidden_dims": [h1, h2]})


def train_jax(task: Task, out: Path):
    import jax
    import jax.numpy as jnp

    key = jax.random.PRNGKey(SEED)
    h1, h2 = (32, 16) if task.n > 8 else (16, 8)
    dims = [task.n, h1, h2, 1]
    params = {}
    for i in range(len(dims) - 1):
        key, k = jax.random.split(key)
        params[f"Dense_{i}"] = {
            "kernel": jax.random.normal(k, (dims[i], dims[i + 1])) * np.sqrt(2.0 / dims[i]),
            "bias": jnp.zeros((dims[i + 1],)),
        }

    def forward(p, x):
        h = x
        n = len(dims) - 1
        for i in range(n):
            h = h @ p[f"Dense_{i}"]["kernel"] + p[f"Dense_{i}"]["bias"]
            if i < n - 1:
                h = jax.nn.relu(h)
        return h.squeeze(-1)

    Xtr, ytr = task.splits["train"]
    pos_w = float((len(ytr) - ytr.sum()) / max(ytr.sum(), 1.0))

    def loss_fn(p, x, y):
        z = forward(p, x)
        bce = jnp.maximum(z, 0) - z * y + jnp.log1p(jnp.exp(-jnp.abs(z)))
        wgt = jnp.where(y == 1, pos_w, 1.0)
        return jnp.mean(wgt * bce)

    Xn = jnp.asarray(task.norm(Xtr), dtype=jnp.float32)
    yt = jnp.asarray(ytr, dtype=jnp.float32)
    lr, b1, b2, eps = 0.005, 0.9, 0.999, 1e-8
    m = jax.tree_util.tree_map(jnp.zeros_like, params)
    v = jax.tree_util.tree_map(jnp.zeros_like, params)
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    @jax.jit
    def adam_step(p, m, v, g, t):
        m = jax.tree_util.tree_map(lambda a, b: b1 * a + (1 - b1) * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: b2 * a + (1 - b2) * b * b, v, g)
        p = jax.tree_util.tree_map(
            lambda p_, m_, v_: p_ - lr * (m_ / (1 - b1 ** t)) / (jnp.sqrt(v_ / (1 - b2 ** t)) + eps), p, m, v)
        return p, m, v

    rng = np.random.default_rng(SEED)
    step = 0
    for _ in range(200):
        perm = rng.permutation(len(ytr))
        for i in range(0, len(ytr), 256):
            idx = perm[i:i + 256]
            step += 1
            _, g = grad_fn(params, Xn[idx], yt[idx])
            params, m, v = adam_step(params, m, v, g, step)

    def predict(X):
        z = forward(params, jnp.asarray(task.norm(X), dtype=jnp.float32))
        return np.asarray(jax.nn.sigmoid(z)).astype(np.float64)

    d = out / f"{task.prefix}-classifier" / "1.1.0"
    d.mkdir(parents=True, exist_ok=True)
    flat = {f"{layer}/{pname}": np.asarray(arr) for layer, pv in params.items() for pname, arr in pv.items()}
    np.savez(d / "params.npz", **flat)
    return task.finish(d, f"{task.prefix}-classifier", "1.1.0", "jax", jax.__version__,
                       f"MLP ({task.n}-{h1}-{h2}-1) trained with JAX and Adam; parameters exported as a flattened npz.",
                       predict, format="npz", artifact_file="params.npz",
                       architecture={"type": "mlp", "hidden_dims": [h1, h2]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=API_DIR / "models")
    args = ap.parse_args()
    tasks = []
    if (DATA / "encoded_for_serving" / "serving_feature_contract.json").exists():
        tasks.append(Task("machine-failure", *load_machine_failure(), default_framework="pytorch"))
    tasks.append(Task("churn", *load_churn(), default_framework=None if tasks else "pytorch"))
    for task in tasks:
        train_numpy(task, args.out)
        for fn in (train_torch, train_jax):
            try:
                fn(task, args.out)
            except ImportError as exc:
                print(f"skipped {fn.__name__}: {exc}")


if __name__ == "__main__":
    main()
