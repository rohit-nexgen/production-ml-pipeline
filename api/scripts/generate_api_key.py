#!/usr/bin/env python3
"""Generate a local demo API key and store it OUTSIDE the repository.

Default file: ~/.config/production-ml-pipeline/api_keys (override with --file or
SERVING_API_KEYS_FILE). The file is created with mode 0600.

Usage:
  python api/scripts/generate_api_key.py            # append a new demo key
  python api/scripts/generate_api_key.py --show     # list stored keys
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serving.config import REPO_ROOT, default_keys_file  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, default=None)
    ap.add_argument("--show", action="store_true", help="print keys already stored in the file")
    args = ap.parse_args()
    path = (args.file.expanduser() if args.file else default_keys_file()).resolve()
    try:
        path.relative_to(REPO_ROOT.resolve())
        sys.exit(f"Refusing to write API keys inside the repository: {path}")
    except ValueError:
        pass
    if args.show:
        print(path.read_text() if path.exists() else f"(no key file at {path})", end="")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    key = "demo_" + secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(key + "\n")
    os.chmod(path, 0o600)
    print(f"Stored new demo API key in {path}")
    print(key)


if __name__ == "__main__":
    main()
