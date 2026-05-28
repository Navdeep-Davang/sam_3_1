# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""Check .env, paths, CUDA, and HF token — no model load."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from load_env import load_project_env, project_root

def main() -> int:
    root = project_root()
    env_file = load_project_env()
    print(f"project_root: {root}")
    print(f".env loaded: {env_file is not None}")

    token = os.environ.get("HF_TOKEN", "").strip()
    print(f"HF_TOKEN set: {bool(token)} (length={len(token) if token else 0})")

    image_path = os.environ.get("SAM_IMAGE_PATH", "")
    print(f"SAM_IMAGE_PATH: {image_path!r}")
    print(f"  exists: {Path(image_path).is_file() if image_path else False}")

    for key in ("SAM_DEVICE", "SAM_PRECISION", "SAM_TEXT_PROMPT"):
        print(f"{key}: {os.environ.get(key, '(unset)')!r}")

    try:
        import torch

        print(f"torch: {torch.__version__}")
        print(f"cuda available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"gpu: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("torch: NOT INSTALLED (activate .venv and install PyTorch)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
