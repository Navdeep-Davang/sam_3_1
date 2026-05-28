# 004 — Local `.env` & Scripts

**Date:** 2026-05-28  
**Source:** `.env.example`, `scripts/` in project root

## Layout

```text
E:\Programs\App\sam_3_1\
  .env              # secrets (gitignored)
  .env.example      # template
  .venv/            # all ML installs (Phase 1)
  inputs/test.jpeg  # user test image
  outputs/          # base; each run → outputs/20260528_143052/
  scripts/
    load_env.py           # loads .env from project root
    run_image_local.py    # smoke test
  doc/
    Action-Plan/
    Log/
    Architecture/
```

## Required `.env` keys (image smoke test)

| Variable | Purpose |
|----------|---------|
| `HF_TOKEN` | HF download auth |
| `SAM_DEVICE` | `cuda` |
| `SAM_PRECISION` | `fp16` or `int8` |
| `SAM_IMAGE_PATH` | Must exist — use `...\inputs\test.jpeg` |
| `SAM_TEXT_PROMPT` | e.g. `penguin` |
| `SAM_OUTPUT_DIR` | Base dir; each run → `outputs/YYYYMMDD_HHMMSS/` + `run_info.txt` |

## Common misconfig

- `.env.example` had `test.jpg` but actual file is **`test.jpeg`** → update `SAM_IMAGE_PATH` in `.env`.

## Windows note (triton)

- `pip install triton` fails on Windows (no wheel).
- Install in venv: `pip install "triton-windows<3.7"` (see `requirements-windows.txt`).
- `scripts/run_image_local.py` has a triton stub fallback; prefer real `triton-windows`.

## Extra venv packages (not in pyproject core)

- `einops` — required by import chain (`sam3.sam.rope`)
- `pycocotools`, `psutil` — pulled in by import chain
- `triton-windows<3.7` — Windows triton
- `python-dotenv` — load `.env`

## Run order

1. `.\.venv\Scripts\Activate.ps1`
2. `python scripts/verify_env.py`
3. `python scripts/run_image_local.py`

`load_project_env()` runs **before** `build_sam3_image_model()` so `HF_TOKEN` is visible to `huggingface_hub`.

## Precision handling (`run_image_local.py`)

| `SAM_PRECISION` | Action |
|-----------------|--------|
| `fp32` | No cast |
| `fp16` | `model.half()` after build |
| `int8` | `torchao` `Int8DynamicActivationInt8WeightConfig` |

Apply precision **after** `build_sam3_image_model()` returns.
