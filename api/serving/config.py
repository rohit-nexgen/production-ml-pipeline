"""Runtime configuration, read from environment variables (prefix ``SERVING_``).

Secrets (API keys) are never read from files inside the repository by default:
the default key file lives in the user's config directory outside the repo.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

API_DIR = Path(__file__).resolve().parent.parent  # .../production-ml-pipeline/api
REPO_ROOT = API_DIR.parent


def default_keys_file() -> Path:
    """Default location for local demo API keys, outside the repository."""
    override = os.environ.get("SERVING_API_KEYS_FILE")
    if override:
        return Path(override).expanduser()
    config_home = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(config_home) / "production-ml-pipeline" / "api_keys"


def _default_model_dirs() -> list[Path]:
    # api/models ships the demo artifacts. The others are conventional places
    # where training code may export artifacts; they are scanned if they exist.
    return [
        API_DIR / "models",
        REPO_ROOT / "models",
        REPO_ROOT / "artifacts",
        REPO_ROOT / "outputs",
    ]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SERVING_", extra="ignore")

    # --- auth ---
    api_keys: str = Field(default="", description="Comma-separated API keys (optional).")
    api_keys_file: Path | None = Field(default=None, description="File with one API key per line.")
    api_key_header: str = "X-API-Key"

    # --- models ---
    model_dirs: str = Field(default="", description="Comma-separated artifact directories to scan.")
    default_model: str = Field(default="", description="Model name to serve by default.")
    default_version: str = Field(default="", description="Version to serve by default.")

    # --- limits ---
    max_batch_size: int = Field(default=100, ge=1)

    # --- rate limiting ---
    rate_limit_enabled: bool = True
    rate_limit_per_key: int = Field(default=60, ge=0, description="Requests per window per API key; 0 disables.")
    rate_limit_per_ip: int = Field(default=120, ge=0, description="Requests per window per client IP; 0 disables.")
    rate_limit_window_seconds: float = Field(default=60.0, gt=0)

    def resolved_model_dirs(self) -> list[Path]:
        if self.model_dirs.strip():
            return [Path(p.strip()).expanduser() for p in self.model_dirs.split(",") if p.strip()]
        return _default_model_dirs()

    def resolved_keys_file(self) -> Path:
        if self.api_keys_file is not None:
            return Path(self.api_keys_file).expanduser()
        return default_keys_file()
