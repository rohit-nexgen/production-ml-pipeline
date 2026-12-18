# Model-serving API (production-ml-pipeline)

Minimal proof-of-concept FastAPI service that serves binary-classification models exported from
PyTorch and JAX training code (plus a NumPy baseline). All models were trained on the synthetic
datasets in `data/synthetic/`.

## Models (`api/models/<name>/<version>/`)

| Model | Version | Framework | Artifact | Features | Default |
|---|---|---|---|---|---|
| machine-failure-classifier | 1.0.0 | PyTorch 2.16 (`torch.export`, `.pt2`) | `model.pt2` | 22 | yes |
| machine-failure-classifier | 1.1.0 | JAX 0.12 | `params.npz` | 22 | |
| machine-failure-baseline | 1.0.0 | NumPy | `model.npz` | 22 | |
| churn-classifier | 1.0.0 | PyTorch 2.16 (`torch.export`, `.pt2`) | `model.pt2` | 4 | |
| churn-classifier | 1.1.0 | JAX 0.12 | `params.npz` | 4 | |
| churn-baseline | 1.0.0 | NumPy | `model.npz` | 4 | |

Retrain/export with `python api/scripts/train_demo_models.py`. The server also scans
`models/`, `artifacts/` and `outputs/` at the repo root for artifacts that follow the same layout
(`metadata.json` with `name`, `version`, `framework`, `inputs.n_features`/`feature_names`, optional
`preprocessing.mean/std`, `threshold`, `classes`, `metrics`). Models load once at startup; `/ready`
returns 200 only after at least one model loaded. A broken artifact is skipped and logged.

## Setup

```bash
cd production-ml-pipeline
python3 -m venv .venv
.venv/bin/pip install -r api/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python api/scripts/generate_api_key.py      # writes a demo key to ~/.config/production-ml-pipeline/api_keys (outside the repo, mode 0600)
```

## Run

```bash
.venv/bin/python -m uvicorn serving.app:app --app-dir api --host 127.0.0.1 --port 8000
```

## Try it

```bash
KEY=$(head -1 ~/.config/production-ml-pipeline/api_keys)
curl -s localhost:8000/health
curl -s localhost:8000/ready
curl -s -H "X-API-Key: $KEY" localhost:8000/v1/models
curl -s -H "X-API-Key: $KEY" localhost:8000/v1/models/metadata
# default model: machine-failure-classifier 1.0.0 (PyTorch), 22 encoded features
curl -s -X POST localhost:8000/v1/predict -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"features": [1.96, 6480.2, 429.6, 24.84, 36.72, 3.149, 1223.9, 54.08, 7.39, 79.2, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]}'
# churn model: 4 raw features
curl -s -X POST localhost:8000/v1/predict -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"features": [20, 42.13, 3, 0.124], "model_name": "churn-classifier", "model_version": "1.0.0"}'
curl -s -X POST localhost:8000/v1/predict/batch -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"instances": [[20, 42.13, 3, 0.124], [45, 82.39, 0, 0.069]], "model_name": "churn-baseline"}'
```

## Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| GET | `/health` | no | Liveness |
| GET | `/ready` | no | Readiness; 503 until a model is loaded |
| GET | `/v1/models` | API key | List model versions |
| GET | `/v1/models/metadata?model_name=&model_version=` | API key | Metadata of default or selected model |
| GET | `/v1/models/{name}/{version}` | API key | Metadata of a specific version |
| POST | `/v1/predict` | API key | Single prediction: `{"features": [...], "model_name"?, "model_version"?}` |
| POST | `/v1/predict/batch` | API key | Batch prediction: `{"instances": [[...], ...]}`, max 100 by default |

Errors share one shape: `{"error": {"code": ..., "message": ..., "details"?: ...}}`.
Missing/invalid key -> 401, bad input -> 422, unknown model -> 404, rate limit -> 429 with `Retry-After`.
Interactive docs: `http://localhost:8000/docs`.

## Configuration (environment variables)

| Variable | Default |
|---|---|
| `SERVING_API_KEYS` | unset (comma-separated keys) |
| `SERVING_API_KEYS_FILE` | `~/.config/production-ml-pipeline/api_keys` |
| `SERVING_MODEL_DIRS` | `api/models`, `models`, `artifacts`, `outputs` |
| `SERVING_DEFAULT_MODEL`, `SERVING_DEFAULT_VERSION` | unset (uses `"default": true` in metadata) |
| `SERVING_MAX_BATCH_SIZE` | 100 |
| `SERVING_RATE_LIMIT_ENABLED` | true |
| `SERVING_RATE_LIMIT_PER_KEY` | 60 per window |
| `SERVING_RATE_LIMIT_PER_IP` | 120 per window |
| `SERVING_RATE_LIMIT_WINDOW_SECONDS` | 60 |

API keys are never stored in the repository. Rate limiting is in-memory and per process.

## Tests

```bash
cd api && ../.venv/bin/python -m pytest -q
```

## Known imperfections

- 7 tests fail on purpose-left state: `test_metadata_default`, `test_single_prediction`,
  `test_prediction_separates_classes`, `test_batch_matches_single`, `test_batch_size_limit`,
  `test_rate_limit_per_key`, `test_loads_artifacts_from_training_output_dir`. They were written when
  `churn-classifier` 1.0.0 was the default and only 3 artifacts existed. The default is now
  `machine-failure-classifier` 1.0.0 (22 features) and 6 artifacts ship, so those tests send 4-feature
  input to the 22-feature default (422) or expect the old default/count. Their original expectations were
  kept unchanged. To use the churn model, pass `"model_name": "churn-classifier"`.
- A request that gives only `model_name` uses that model's latest version (for example
  `churn-classifier` resolves to 1.1.0, the JAX model).
- Model quality is demo-grade: on the machine-failure test split the NumPy baseline (ROC AUC 0.92)
  beats the PyTorch (0.83) and JAX (0.84) MLPs.
