# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""Load `.env` from the project root before Hugging Face or SAM imports."""

from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_project_env() -> Path | None:
    """Load `.env` if present. Returns path loaded or None."""
    env_path = project_root() / ".env"
    if not env_path.is_file():
        return None
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise ImportError(
            "python-dotenv is required to load .env. "
            "Install in your venv: pip install python-dotenv"
        ) from exc
    load_dotenv(env_path, override=False)
    return env_path


def require_hf_token() -> str:
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. Add it to .env (see .env.example) or run: "
            "hf auth login"
        )
    return token
