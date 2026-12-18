# production-ml-pipeline

This repository is a proof-of-concept demo.

A machine learning pipeline demo that covers training, evaluation, and local serving of binary classification models built with PyTorch and JAX. The FastAPI service defaults to the 22-feature machine-failure classifier and also serves churn models.

The demo includes synthetic datasets and saved model artifacts. Model metadata records evaluation metrics such as accuracy, precision, recall, F1, ROC AUC, and log loss.

## What it includes

- `api/scripts/train_demo_models.py`: trains and exports machine-failure and churn demo models.
  - `machine-failure-classifier` 1.0.0, the default PyTorch model, plus a JAX version and NumPy baseline.
  - `churn-classifier` 1.0.0, a PyTorch model saved with `torch.export`.
  - `churn-classifier` 1.1.0, a JAX model.
  - `churn-baseline` 1.0.0, a NumPy logistic regression model that runs without PyTorch or JAX.
- `api/models/`: the exported models, each with a `metadata.json` file that records its evaluation metrics.
- `api/serving/`: the FastAPI serving application, with adapters for PyTorch, JAX, and NumPy models, API-key authentication, and rate limiting.
- `api/scripts/generate_api_key.py`: generates a local demo API key.
- `api/models/` also includes `machine-failure-baseline` and `machine-failure-classifier` models.
- `api/tests/`: tests for the serving API.
- `data/synthetic/`: synthetic machine-failure and churn datasets, train, validation, and test splits, serving feature examples, an anonymization example, dataset generators, and `validate_datasets.py`.

## Tech stack

Python, PyTorch, JAX, NumPy, FastAPI, and Pydantic. Docker and GitHub Actions are used for packaging and continuous integration.

## API endpoints

- `GET /health` and `GET /ready`
- `GET /v1/models`
- `GET /v1/models/metadata`
- `GET /v1/models/{model_name}/{model_version}`
- `POST /v1/predict` and `POST /v1/predict/batch`

Protected endpoints require an API key in the `X-API-Key` header. Interactive API documentation is available at `/docs` while the server is running.

## Run locally

Requires Python 3.12 or later.

```bash
python -m venv .venv
.venv/bin/python -m pip install -r api/requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python api/scripts/generate_api_key.py
.venv/bin/python -m uvicorn serving.app:app --app-dir api --host 127.0.0.1 --port 8000
```

The generated key is printed and stored outside the repository. The local service reads it from that key file; see `api/README.md` for prediction examples and configuration.

## Run with Docker

```bash
export SERVING_API_KEYS="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose up --build -d
curl -H "X-API-Key: $SERVING_API_KEYS" http://127.0.0.1:8000/v1/models
```

Docker Compose passes the generated key to the container; check `http://127.0.0.1:8000/health` for liveness. Stop the local container with `docker compose down`.

## Tests

```bash
(cd api && pytest -q)
python3 data/synthetic/validate_datasets.py
```

## Configuration

`.env.example` lists the `SERVING_` environment variables for API keys, model directories, the default model and version, batch size, and rate limits. Keep real keys out of Git. The generated local key file is used by the non-Docker setup.

## Continuous integration

`.github/workflows/ci.yml` runs linting and tests and builds the Docker image without pushing it to a registry. `.github/workflows/train-evaluate.yml` runs the training script only when started manually and saves the model artifacts. `deploy/` contains deployment notes and example hosting templates that are not applied automatically.
