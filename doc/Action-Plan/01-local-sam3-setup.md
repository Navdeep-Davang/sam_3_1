---
title: Local SAM 3 Image Inference Setup
status: in_progress
scope: static_image_only
hardware: GTX_1650_4GB
architecture_refs:
  - doc/Architecture/image-inference-pipeline.md
---

# 01 — Local SAM 3 Setup (Image Only)

## Goal

Run **text-prompted segmentation on a single static image** locally using:

- Project venv (no global Python pollution)
- `.env` for `HF_TOKEN` and paths
- FP16 first; INT8 fallback if VRAM OOM

**Out of scope (later):** video tracking, SAM 3.1 multiplex, notebooks, training, flash-attn.

---

## Prerequisites (user)

| Item | Status | Notes |
|------|--------|-------|
| Repo cloned at `E:\Programs\App\sam_3_1` | done | Upstream `facebookresearch/sam3` tree |
| `.env` with `HF_TOKEN` | done | Do not commit |
| Gated license accepted on HF | verify | [facebook/sam3](https://huggingface.co/facebook/sam3) |
| Test image in `inputs/` | done | File: `inputs/test.jpeg` |
| `SAM_IMAGE_PATH` matches real file | verify | Must be `.jpeg` not `.jpg` if that is what exists |

---

## Phase 1 — Virtual environment

| ID | Task | Status |
|----|------|--------|
| 1.1 | Create `.venv` with Python 3.12 | done |
| 1.2 | Upgrade `pip`, `wheel` inside venv | done |
| 1.3 | Install PyTorch `2.10.0` + torchvision (`cu128`; fallback `cu126`) | done |
| 1.4 | Verify `torch.cuda.is_available()` and GPU name | done |
| 1.5 | Log results to `doc/Log/005-implementation-runs.md` | done |

**Commands (PowerShell, project root):**

```powershell
cd E:\Programs\App\sam_3_1
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

---

## Phase 2 — Install SAM 3 package (editable)

| ID | Task | Status |
|----|------|--------|
| 2.1 | `pip install -e .` (core deps from `pyproject.toml`) | done |
| 2.2 | `pip install python-dotenv pillow einops` (local runner + import chain) | done |
| 2.2b | Windows extras: `triton-windows`, `pycocotools`, `psutil` (see `requirements-windows.txt`) | done |
| 2.3 | Optional: `pip install torchao` (only if Phase 5 needs INT8) | pending |
| 2.4 | Log package versions | done |

---

## Phase 3 — Hugging Face auth & download

| ID | Task | Status |
|----|------|--------|
| 3.1 | Confirm `HF_TOKEN` loads from `.env` via `scripts/verify_env.py` | done |
| 3.2 | Test HF identity: `hf auth whoami` (venv) — **run when laptop idle** | pending |
| 3.3 | Prefetch image checkpoint `sam3.pt` from `facebook/sam3` | in_progress |
| 3.4 | Log checkpoint path + file size (no token in log) | pending |

**Note:** `build_sam3_image_model()` defaults to `download_ckpt_from_hf(version="sam3")` — not `sam3.1_multiplex.pt`. See `doc/Log/003-hf-checkpoints.md`.

---

## Phase 4 — Config alignment

| ID | Task | Status |
|----|------|--------|
| 4.1 | Set `SAM_IMAGE_PATH=E:\Programs\App\sam_3_1\inputs\test.jpeg` in `.env` | **NEXT STEP — user** (`.env` still has `.jpg`; file is `.jpeg`) |
| 4.2 | Set `SAM_PRECISION=fp16`, `SAM_DEVICE=cuda` | done |
| 4.3 | Sync `.env.example` with `test.jpeg` default | done |

---

## Phase 5 — First inference (smoke test)

| ID | Task | Status |
|----|------|--------|
| 5.1 | Run `python scripts/run_image_local.py` (venv active) | **blocked** — do after 4.1 + when laptop idle (downloads ~3GB + GPU load) |
| 5.2 | Confirm masks returned for `SAM_TEXT_PROMPT` | pending |
| 5.3 | Record peak VRAM / errors in log | pending |
| 5.4 | If CUDA OOM → set `SAM_PRECISION=int8`, install `torchao`, retry | pending |

---

## Phase 6 — Outputs & hardening (after smoke test)

| ID | Task | Status |
|----|------|--------|
| 6.1 | Save overlay masks to `outputs/` | done |
| 6.2 | `scripts/verify_env.py` (checks paths, HF, CUDA; no inference) | done |
| 6.3 | Document common errors in `doc/Log/006-troubleshooting.md` | pending |

---

## Phase 7 — Optional later

| ID | Task | Status |
|----|------|--------|
| 7.1 | Video path + `sam3.1_multiplex.pt` | deferred |
| 7.2 | Example notebooks `pip install -e ".[notebooks]"` | deferred |
| 7.3 | flash-attn / compile optimizations | deferred |

---

## Architecture reference

- [Image inference pipeline](../Architecture/image-inference-pipeline.md)

## Knowledge logs

| Log | Topic |
|-----|--------|
| [001](../Log/001-hardware-and-os.md) | This PC |
| [002](../Log/002-upstream-sam3-repo.md) | GitHub repo facts |
| [003](../Log/003-hf-checkpoints.md) | HF repos & files |
| [004](../Log/004-env-and-local-scripts.md) | `.env` + our scripts |
| [005](../Log/005-implementation-runs.md) | Command run diary |
