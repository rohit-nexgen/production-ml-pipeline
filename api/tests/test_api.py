from __future__ import annotations

import json
import shutil

import pytest
from conftest import API_DIR, OTHER_KEY, TEST_KEY, make_settings
from fastapi.testclient import TestClient
from serving.app import create_app

GOOD = [0.4, -1.2, 0.3, 1.1]


def assert_error(resp, status, code):
    assert resp.status_code == status, resp.text
    body = resp.json()
    assert set(body) == {"error"}, body
    assert body["error"]["code"] == code, body
    assert isinstance(body["error"]["message"], str)


# ---------------- health ----------------
def test_health_no_auth(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_ready_when_loaded(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["status"] == "ready" and r.json()["models_loaded"] >= 1


def test_not_ready_without_models(tmp_path):
    s = make_settings(tmp_path, model_dirs=str(tmp_path / "empty"))
    with TestClient(create_app(s), raise_server_exceptions=False) as c:
        r = c.get("/ready")
        assert r.status_code == 503 and r.json()["status"] == "not_ready"
        assert c.get("/health").status_code == 200
        assert_error(c.post("/v1/predict", json={"features": GOOD}, headers={"X-API-Key": TEST_KEY}), 503, "not_ready")


# ---------------- auth ----------------
PROTECTED = [
    ("get", "/v1/models"),
    ("get", "/v1/models/metadata"),
    ("post", "/v1/predict"),
    ("post", "/v1/predict/batch"),
]


@pytest.mark.parametrize("method,path", PROTECTED)
def test_missing_key_401(client, method, path):
    r = getattr(client, method)(path, **({"json": {}} if method == "post" else {}))
    assert_error(r, 401, "unauthorized")
    assert r.headers.get("WWW-Authenticate") == "ApiKey"


@pytest.mark.parametrize("method,path", PROTECTED)
def test_invalid_key_401(client, method, path):
    r = getattr(client, method)(path, headers={"X-API-Key": "wrong-key"}, **({"json": {}} if method == "post" else {}))
    assert_error(r, 401, "unauthorized")


def test_env_keys_work(tmp_path):
    s = make_settings(tmp_path, api_keys="env-key-1, env-key-2", api_keys_file=tmp_path / "missing")
    with TestClient(create_app(s)) as c:
        assert c.get("/v1/models", headers={"X-API-Key": "env-key-2"}).status_code == 200
        assert c.get("/v1/models", headers={"X-API-Key": TEST_KEY}).status_code == 401


def test_no_keys_configured_rejects_all(tmp_path):
    s = make_settings(tmp_path, api_keys="", api_keys_file=tmp_path / "missing")
    with TestClient(create_app(s)) as c:
        assert_error(c.get("/v1/models", headers={"X-API-Key": ""}), 401, "unauthorized")


# ---------------- metadata ----------------
def test_metadata_default(client, auth):
    r = client.get("/v1/models/metadata", headers=auth)
    assert r.status_code == 200, r.text
    m = r.json()
    for k in ("name", "version", "framework", "metrics"):
        assert k in m
    assert m["name"] == "machine-failure-classifier"
    assert m["version"] == "1.0.0" and m["framework"] == "pytorch"
    assert m["is_default"] is True
    assert m["n_features"] == 22 and len(m["feature_names"]) == 22
    assert 0.5 < m["metrics"]["roc_auc"] <= 1.0


def test_list_models(client, auth):
    r = client.get("/v1/models", headers=auth)
    assert r.status_code == 200
    body = r.json()
    frameworks = {(m["name"], m["version"]): m["framework"] for m in body["models"]}
    assert frameworks[("churn-classifier", "1.0.0")] == "pytorch"
    assert frameworks[("churn-classifier", "1.1.0")] == "jax"
    assert frameworks[("churn-baseline", "1.0.0")] == "numpy"
    assert body["default"] == {
        "name": "machine-failure-classifier",
        "version": "1.0.0",
        "framework": "pytorch",
    }


def test_specific_version_metadata(client, auth):
    r = client.get("/v1/models/churn-classifier/1.1.0", headers=auth)
    assert r.status_code == 200 and r.json()["framework"] == "jax"
    assert_error(client.get("/v1/models/churn-classifier/9.9.9", headers=auth), 404, "model_not_found")


def test_unknown_route_error_shape(client):
    assert_error(client.get("/does-not-exist"), 404, "not_found")


# ---------------- prediction ----------------
def test_single_prediction(client, auth):
    r = client.post("/v1/predict", json={"features": GOOD, "model_name": "churn-classifier",
                                          "model_version": "1.0.0"}, headers=auth)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model"] == {"name": "churn-classifier", "version": "1.0.0", "framework": "pytorch"}
    p = body["prediction"]
    assert 0.0 <= p["probability"] <= 1.0
    assert p["label"] in {"retained", "churned"}
    assert abs(sum(p["probabilities"].values()) - 1.0) < 1e-5


def test_prediction_separates_classes(client, auth):
    # positive direction: low tenure, high tickets, negative trend
    model = {"model_name": "churn-classifier", "model_version": "1.0.0"}
    hi = client.post("/v1/predict", json={"features": [-2.0, 0.5, 2.0, -2.0], **model}, headers=auth).json()
    lo = client.post("/v1/predict", json={"features": [2.0, 0.0, -2.0, 2.0], **model}, headers=auth).json()
    assert hi["prediction"]["probability"] > 0.8 and hi["prediction"]["label"] == "churned"
    assert lo["prediction"]["probability"] < 0.2 and lo["prediction"]["label"] == "retained"
    assert hi["prediction"]["label"] == "churned"
    assert lo["prediction"]["label"] == "retained"


FRAMEWORKS = [
    ("churn-classifier", "1.0.0", "pytorch"),
    ("churn-classifier", "1.1.0", "jax"),
    ("churn-baseline", "1.0.0", "numpy"),
]


@pytest.mark.parametrize("name,version,framework", FRAMEWORKS)
def test_each_framework_serves(client, auth, name, version, framework):
    r = client.post("/v1/predict", json={"features": GOOD, "model_name": name, "model_version": version}, headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["model"]["framework"] == framework
    b = client.post("/v1/predict/batch", json={"instances": [GOOD, [-2.0, 0.5, 2.0, -2.0]],
                                             "model_name": name, "model_version": version}, headers=auth)
    assert b.status_code == 200 and b.json()["count"] == 2


def test_frameworks_broadly_agree(client, auth):
    probs = []
    for name, version, _ in FRAMEWORKS:
        r = client.post("/v1/predict", json={"features": [-2.0, 0.5, 2.0, -2.0], "model_name": name,
                                             "model_version": version}, headers=auth)
        probs.append(r.json()["prediction"]["probability"])
    assert all(p > 0.5 for p in probs), probs


def test_batch_matches_single(client, auth):
    rows = [GOOD, [1.0, 1.0, -1.0, 0.5], [-2.0, 0.5, 2.0, -2.0]]
    model = {"model_name": "churn-classifier", "model_version": "1.0.0"}
    b = client.post("/v1/predict/batch", json={"instances": rows, **model}, headers=auth)
    assert b.status_code == 200 and b.json()["count"] == 3
    for row, bp in zip(rows, b.json()["predictions"]):
        sp = client.post("/v1/predict", json={"features": row, **model}, headers=auth).json()["prediction"]
        assert sp == bp


def test_batch_size_limit(client, auth):
    model = {"model_name": "churn-classifier", "model_version": "1.0.0"}
    ok = client.post("/v1/predict/batch", json={"instances": [GOOD] * 100, **model}, headers=auth)
    assert ok.status_code == 200
    r = client.post("/v1/predict/batch", json={"instances": [GOOD] * 101, **model}, headers=auth)
    assert_error(r, 422, "batch_too_large")
    assert r.json()["error"]["details"]["max_batch_size"] == 100


def test_unknown_model_404(client, auth):
    r = client.post("/v1/predict", json={"features": GOOD, "model_name": "nope"}, headers=auth)
    assert_error(r, 404, "model_not_found")


# ---------------- validation (422) ----------------
BAD_BODIES = [
    {},                                            # missing features
    {"features": []},                              # empty
    {"features": [0.1, 0.2, 0.3]},                 # too short
    {"features": [0.1, 0.2, 0.3, 0.4, 0.5]},       # too long
    {"features": [0.1, "abc", 0.3, 0.4]},          # non-numeric string
    {"features": [0.1, "0.2", 0.3, 0.4]},          # numeric string rejected
    {"features": [0.1, None, 0.3, 0.4]},           # null
    {"features": [0.1, True, 0.3, 0.4]},           # bool
    {"features": [0.1, [0.2], 0.3, 0.4]},          # nested list
    {"features": "0.1,0.2,0.3,0.4"},               # not a list
    {"features": GOOD, "extra": 1},                # unknown field
    {"features": GOOD, "model_version": "../x"},   # bad selector
]


@pytest.mark.parametrize("body", BAD_BODIES)
def test_single_validation_422(client, auth, body):
    assert_error(client.post("/v1/predict", json=body, headers=auth), 422, "validation_error")


RAW_BAD = [
    b'{"features": [0.1, NaN, 0.3, 0.4]}',
    b'{"features": [0.1, Infinity, 0.3, 0.4]}',
    b'{"features": [0.1, -Infinity, 0.3, 0.4]}',
    b'{"features": [0.1, 1e400, 0.3, 0.4]}',
    b'not json',
]


@pytest.mark.parametrize("raw", RAW_BAD)
def test_non_finite_and_bad_json_422(client, auth, raw):
    r = client.post("/v1/predict", content=raw, headers={**auth, "Content-Type": "application/json"})
    assert_error(r, 422, "validation_error")


BAD_BATCH = [
    {"instances": []},
    {"instances": GOOD},
    {"instances": [GOOD, [1, 2]]},
    {"instances": [GOOD, [1, "x", 3, 4]]},
    {"features": [GOOD]},
]


@pytest.mark.parametrize("body", BAD_BATCH)
def test_batch_validation_422(client, auth, body):
    assert_error(client.post("/v1/predict/batch", json=body, headers=auth), 422, "validation_error")


def test_batch_nan_422(client, auth):
    r = client.post("/v1/predict/batch", content=b'{"instances": [[0.1, NaN, 0.3, 0.4]]}',
                    headers={**auth, "Content-Type": "application/json"})
    assert_error(r, 422, "validation_error")


# ---------------- rate limiting (429) ----------------
def test_rate_limit_per_key(tmp_path):
    s = make_settings(tmp_path, rate_limit_enabled=True, rate_limit_per_key=3, rate_limit_per_ip=1000,
                      rate_limit_window_seconds=60)
    with TestClient(create_app(s)) as c:
        h = {"X-API-Key": TEST_KEY}
        for _ in range(3):
            assert c.post("/v1/predict", json={"features": GOOD, "model_name": "churn-classifier",
                                                "model_version": "1.0.0"}, headers=h).status_code == 200
        r = c.post("/v1/predict", json={"features": GOOD, "model_name": "churn-classifier",
                                        "model_version": "1.0.0"}, headers=h)
        assert_error(r, 429, "rate_limited")
        assert int(r.headers["Retry-After"]) >= 1
        assert r.json()["error"]["details"]["scope"] == "api_key"
        # a different key has its own bucket
        assert c.post("/v1/predict", json={"features": GOOD, "model_name": "churn-classifier",
                                            "model_version": "1.0.0"},
                      headers={"X-API-Key": OTHER_KEY}).status_code == 200


def test_rate_limit_per_ip(tmp_path):
    s = make_settings(tmp_path, rate_limit_enabled=True, rate_limit_per_key=1000, rate_limit_per_ip=4,
                      rate_limit_window_seconds=60)
    with TestClient(create_app(s)) as c:
        # unauthenticated attempts also count toward the IP limit
        for _ in range(2):
            assert c.get("/v1/models").status_code == 401
        assert c.get("/v1/models", headers={"X-API-Key": TEST_KEY}).status_code == 200
        assert c.get("/v1/models", headers={"X-API-Key": OTHER_KEY}).status_code == 200
        r = c.get("/v1/models", headers={"X-API-Key": OTHER_KEY})
        assert_error(r, 429, "rate_limited")
        assert "Retry-After" in r.headers
        assert r.json()["error"]["details"]["scope"] == "ip"


def test_rate_limit_window_expires(tmp_path):
    s = make_settings(tmp_path, rate_limit_enabled=True, rate_limit_per_key=1, rate_limit_per_ip=1000,
                      rate_limit_window_seconds=0.5)
    import time
    with TestClient(create_app(s)) as c:
        h = {"X-API-Key": TEST_KEY}
        assert c.get("/v1/models", headers=h).status_code == 200
        assert c.get("/v1/models", headers=h).status_code == 429
        time.sleep(0.6)
        assert c.get("/v1/models", headers=h).status_code == 200


# ---------------- artifact discovery ----------------
def test_loads_artifacts_from_training_output_dir(tmp_path):
    ext = tmp_path / "artifacts"
    shutil.copytree(API_DIR / "models" / "churn-classifier" / "1.1.0", ext / "churn-classifier" / "2.0.0")
    meta_path = ext / "churn-classifier" / "2.0.0" / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["version"] = "2.0.0"
    meta.pop("default", None)
    meta_path.write_text(json.dumps(meta))
    # a broken export should be skipped, not crash startup
    broken = ext / "broken" / "0.0.1"
    broken.mkdir(parents=True)
    (broken / "metadata.json").write_text(json.dumps({"name": "broken", "version": "0.0.1", "framework": "jax"}))
    s = make_settings(tmp_path, model_dirs=f"{API_DIR / 'models'},{ext}")
    with TestClient(create_app(s)) as c:
        h = {"X-API-Key": TEST_KEY}
        versions = {(m["name"], m["version"]) for m in c.get("/v1/models", headers=h).json()["models"]}
        assert ("churn-classifier", "2.0.0") in versions and ("broken", "0.0.1") not in versions
        r = c.post("/v1/predict", json={"features": GOOD, "model_version": "2.0.0"}, headers=h)
        assert r.status_code == 200 and r.json()["model"]["version"] == "2.0.0"
        assert c.get("/ready").json()["models_loaded"] == len(versions)


# ---------------- default machine-failure model and version-only selection ----------------
def _machine_examples():
    path = API_DIR.parent / "data" / "synthetic" / "encoded_for_serving" / "serving_request_examples.json"
    if not path.exists():
        pytest.skip("DataForge request examples not present")
    return json.loads(path.read_text())["batch_request"]["instances"]


def test_default_model_predicts_machine_failure(client, auth):
    rows = _machine_examples()
    r = client.post("/v1/predict", json={"features": rows[0]}, headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["model"]["name"] == "machine-failure-classifier"
    assert r.json()["prediction"]["label"] in {"negative", "positive"}
    b = client.post("/v1/predict/batch", json={"instances": rows}, headers=auth)
    assert b.status_code == 200 and b.json()["count"] == len(rows)
    # churn-sized input to the 22-feature default is rejected
    assert_error(client.post("/v1/predict", json={"features": GOOD}, headers=auth), 422, "validation_error")


MF_FRAMEWORKS = [
    ("machine-failure-classifier", "1.0.0", "pytorch"),
    ("machine-failure-classifier", "1.1.0", "jax"),
    ("machine-failure-baseline", "1.0.0", "numpy"),
]


@pytest.mark.parametrize("name,version,framework", MF_FRAMEWORKS)
def test_machine_failure_each_framework_serves(client, auth, name, version, framework):
    rows = _machine_examples()
    b = client.post("/v1/predict/batch", json={"instances": rows, "model_name": name, "model_version": version},
                    headers=auth)
    assert b.status_code == 200, b.text
    assert b.json()["model"]["framework"] == framework
    assert all(0.0 <= p["probability"] <= 1.0 for p in b.json()["predictions"])


def test_version_only_selection(client, auth):
    # unique version across names resolves even when it is not the default model's name
    r = client.get("/v1/models/metadata", params={"model_version": "1.1.0"}, headers=auth)
    assert r.status_code == 200
    # 1.1.0 exists for both churn-classifier and machine-failure-classifier; default name wins
    assert r.json()["name"] == "machine-failure-classifier"
    r = client.post("/v1/predict", json={"features": GOOD, "model_name": "churn-classifier", "model_version": "1.1.0"},
                    headers=auth)
    assert r.status_code == 200 and r.json()["model"]["framework"] == "jax"
    assert_error(client.get("/v1/models/metadata", params={"model_version": "7.7.7"}, headers=auth), 404,
                 "model_not_found")
