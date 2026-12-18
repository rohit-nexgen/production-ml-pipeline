"""API-key authentication.

Keys come from the ``SERVING_API_KEYS`` environment variable and/or a key file
(default: ``~/.config/production-ml-pipeline/api_keys``, outside the repo).
Only SHA-256 hashes of keys are kept in memory, and comparisons are constant time.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from pathlib import Path

logger = logging.getLogger("serving.auth")


def _hash(key: str) -> bytes:
    return hashlib.sha256(key.encode("utf-8")).digest()


def parse_keys_text(text: str) -> list[str]:
    keys: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        keys.append(line)
    return keys


class APIKeyStore:
    def __init__(self, keys: list[str] | None = None) -> None:
        self._hashes: list[bytes] = []
        for k in keys or []:
            self.add(k)

    def add(self, key: str) -> None:
        h = _hash(key)
        if h not in self._hashes:
            self._hashes.append(h)

    @classmethod
    def load(cls, env_keys: str = "", keys_file: Path | None = None) -> "APIKeyStore":
        store = cls()
        for k in (env_keys or "").split(","):
            k = k.strip()
            if k:
                store.add(k)
        if keys_file is not None and keys_file.exists():
            for k in parse_keys_text(keys_file.read_text(encoding="utf-8")):
                store.add(k)
        if len(store) == 0:
            logger.warning(
                "No API keys configured. Protected endpoints will reject every request. "
                "Generate a local demo key with: python api/scripts/generate_api_key.py"
            )
        return store

    def __len__(self) -> int:
        return len(self._hashes)

    def verify(self, candidate: str | None) -> bool:
        if not candidate:
            return False
        h = _hash(candidate)
        ok = False
        for known in self._hashes:
            # evaluate every key so timing does not reveal which one matched
            ok |= hmac.compare_digest(h, known)
        return ok

    @staticmethod
    def fingerprint(key: str) -> str:
        """Short non-reversible identifier for a key, used for per-key rate limiting."""
        return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
