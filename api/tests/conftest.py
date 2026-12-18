from __future__ import annotations

import sys
from pathlib import Path

import pytest

API_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(API_DIR))

from serving.config import Settings  # noqa: E402

TEST_KEY = "test-demo-key-0123456789"
OTHER_KEY = "test-demo-key-abcdef"


def make_settings(tmp_path: Path, **overrides) -> Settings:
    keys_file = tmp_path / "api_keys"
    keys_file.write_text(f"# demo keys\n{TEST_KEY}\n{OTHER_KEY}\n")
    base = dict(
        api_keys="",
        api_keys_file=keys_file,
        model_dirs=str(API_DIR / "models"),
        rate_limit_enabled=False,
        max_batch_size=100,
    )
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings):
    from fastapi.testclient import TestClient
    from serving.app import create_app

    with TestClient(create_app(settings), raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def auth():
    return {"X-API-Key": TEST_KEY}
