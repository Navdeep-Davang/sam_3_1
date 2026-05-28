# Local SAM 3 Setup (Windows)

This document explains **how this project runs SAM 3 on your PC** — environment, Hugging Face weights, scripts, and outputs.

The upstream Meta repo lives in the same folder (`README.md` is the official SAM 3 documentation). **This file** covers the **local wrapper**: `.venv`, `.env`, and `scripts/run_image_local.py`.

**Scope:** static **image + text prompt** inference only. Video, SAM 3.1 multiplex, and training are out of scope here (see [Out of scope](#out-of-scope)).

---

## What you get

| Feature | Supported |
|---------|-----------|
| Text prompt segmentation on one image | Yes |
| Automatic HF checkpoint download | Yes (first run) |
| Windows + GTX 1650 (4 GB VRAM) | Yes (with `fp16`) |
| Video / tracking | No (needs `sam3.1_multiplex.pt`) |
| Training / fine-tuning on this GPU | No (see [Training](#training-not-on-this-setup)) |

---

## Project layout

```text
sam_3_1/
├── .env                    # Your secrets & run settings (gitignored — create from .env.example)
├── .env.example            # Template (safe to commit)
├── .venv/                  # Python virtual environment — use this for all commands
├── inputs/                 # Put test images here
├── outputs/                # Each run → outputs/YYYYMMDD_HHMMSS/
├── scripts/
│   ├── load_env.py         # Loads .env before HF / SAM imports
│   ├── verify_env.py       # Checks config & CUDA (no model download)
│   └── run_image_local.py  # Main entrypoint: download (if needed) + infer + save
├── sam3/                   # Upstream Meta SAM 3 package (pip install -e .)
├── requirements-windows.txt
├── README.md               # Official Meta SAM 3 readme
├── README-LOCAL-SETUP.md   # This file
└── doc/                    # Action plan, logs, architecture notes
```

---

## How it works (end-to-end)

```mermaid
flowchart TD
  A[Activate .venv] --> B[python scripts/run_image_local.py]
  B --> C[load_env.py reads .env + HF_TOKEN]
  C --> D[build_sam3_image_model]
  D --> E{sam3.pt in HF cache?}
  E -->|No| F[Download facebook/sam3 from Hugging Face]
  E -->|Yes| G[Load cached sam3.pt]
  F --> G
  G --> H[Build model on GPU/CPU]
  H --> I[Sam3Processor: set_image]
  I --> J[set_text_prompt]
  J --> K[Save masks to outputs/timestamp/]
```

### When are Hugging Face weights downloaded?

| Action | Downloads weights? |
|--------|-------------------|
| `pip install -e .` | No |
| `python scripts/verify_env.py` | No |
| **`python scripts/run_image_local.py`** | **Yes — on first run** (if cache is empty) |

Download is triggered inside `build_sam3_image_model()` when:

- `load_from_HF` is enabled (default), and
- `SAM_CHECKPOINT_PATH` is **not** set.

Code path: `sam3/model_builder.py` → `download_ckpt_from_hf(version="sam3")`.

**What gets downloaded:**

| Hugging Face repo | File | Size (approx.) | Used for |
|-------------------|------|----------------|----------|
| [`facebook/sam3`](https://huggingface.co/facebook/sam3) | `sam3.pt` | ~3 GB | **Image + text (this setup)** |
| [`facebook/sam3.1`](https://huggingface.co/facebook/sam3.1) | `sam3.1_multiplex.pt` | ~3.5 GB | Video multiplex — **not used** by `run_image_local.py` |

**Where files are stored (default):**

```text
C:\Users\<you>\.cache\huggingface\hub\
```

Optional: set `HF_HOME` or `HF_HUB_CACHE` in `.env` to change the cache location (see `.env.example`).

After the first successful download, later runs reuse the cache (no re-download unless you clear it).

---

## Prerequisites

1. **Windows 10/11** with an NVIDIA GPU (tested: GTX 1650 4 GB).
2. **Python 3.12** installed (`py -3.12`).
3. **CUDA-capable PyTorch** (installed inside `.venv`, not globally).
4. **Hugging Face account** with access to gated models:
   - Open [facebook/sam3](https://huggingface.co/facebook/sam3) and **accept the license**.
   - Create a **Read** token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

---

## First-time setup

All commands from the project root (`E:\Programs\App\sam_3_1` or your clone path).

### 1. Create virtual environment

```powershell
cd E:\Programs\App\sam_3_1
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel
```

### 2. Install PyTorch (CUDA)

```powershell
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

### 3. Install SAM 3 and Windows extras

```powershell
pip install -e .
pip install -r requirements-windows.txt
```

`requirements-windows.txt` adds: `python-dotenv`, `einops`, `triton-windows`, `pycocotools`, `psutil`.

### 4. Configure environment

```powershell
copy .env.example .env
```

Edit `.env`:

| Variable | Required | Description |
|----------|----------|-------------|
| `HF_TOKEN` | Yes | Your `hf_...` token |
| `SAM_DEVICE` | Yes | `cuda` or `cpu` |
| `SAM_PRECISION` | Yes | `fp16` (recommended on 4 GB), `int8`, or `fp32` |
| `SAM_IMAGE_PATH` | Yes | Full path to input image (must exist) |
| `SAM_TEXT_PROMPT` | Yes | Short phrase, e.g. `solar panel on roof` |
| `SAM_OUTPUT_DIR` | Optional | Default: `outputs/` under project root |
| `SAM_CHECKPOINT_PATH` | Optional | Local `sam3.pt` — skips HF download |
| `SAM_LOAD_FROM_HF` | Optional | Set `0` to disable download (needs `SAM_CHECKPOINT_PATH`) |

**Important:** `SAM_IMAGE_PATH` must match the real file extension (`test.jpeg` vs `test.jpg`).

---

## Running inference

### Step 1 — Verify (optional, no download)

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/verify_env.py
```

Checks: `.env` loaded, token present, image path exists, CUDA available.

### Step 2 — Run inference

```powershell
python scripts/run_image_local.py
```

**First run:** downloads `sam3.pt` from Hugging Face (several GB — can take minutes).  
**Later runs:** loads from cache and starts faster.

### Step 3 — Check outputs

Each run creates a timestamp folder:

```text
outputs/20260528_171900/
├── run_info.txt              # prompt, image path, mask count
├── <prompt>_mask_0_....png # binary masks
├── <prompt>_overlay.png      # masks drawn on image
└── <prompt>_no_masks.txt     # only if zero masks matched
```

---

## Environment variables reference

Full template: [`.env.example`](.env.example).

```powershell
# Hugging Face auth (required for first download)
HF_TOKEN=hf_your_token_here

# Inference settings
SAM_DEVICE=cuda
SAM_PRECISION=fp16
SAM_IMAGE_PATH=E:\Programs\App\sam_3_1\inputs\solar_panel.jpg
SAM_TEXT_PROMPT=find the solar panel on the roof
SAM_OUTPUT_DIR=E:\Programs\App\sam_3_1\outputs

# Optional: use a local checkpoint copy (no network)
# SAM_CHECKPOINT_PATH=E:\Programs\App\sam_3_1\checkpoints\sam3.pt
# SAM_LOAD_FROM_HF=0
```

Note: `.env.example` includes `SAM_CHECKPOINT_VERSION=sam3` for documentation. The current `run_image_local.py` always uses the **image** builder → `facebook/sam3` / `sam3.pt`.

---

## Windows-specific behavior

| Issue | What we do |
|-------|------------|
| No official `triton` wheel on Windows | Install `triton-windows`; script also has a fallback stub |
| GTX 1650 (Turing) + FP16 NaN masks | Script uses **bfloat16 autocast** when GPU compute capability &lt; 8 |
| 4 GB VRAM tight | Use `SAM_PRECISION=fp16`; if OOM try `int8` + `pip install torchao` |

Details: [`doc/Log/006-troubleshooting.md`](doc/Log/006-troubleshooting.md).

---

## Troubleshooting (quick)

| Problem | Fix |
|---------|-----|
| `HF_TOKEN is not set` | Add token to `.env` |
| 401 / gated repo error | Accept license on HF; refresh token |
| `SAM_IMAGE_PATH must point to an image` | Fix path/extension in `.env` |
| CUDA OOM | Close other GPU apps; `SAM_PRECISION=fp16` or `int8` |
| Mask PNGs all black but scores look good | Fixed in script (bfloat16 on Turing) — pull latest `run_image_local.py` |
| `No module named 'einops'` | `pip install einops` in `.venv` |
| Download interrupted | Re-run when idle; HF cache resumes in `%USERPROFILE%\.cache\huggingface\hub` |

Full list: [`doc/Log/006-troubleshooting.md`](doc/Log/006-troubleshooting.md).

---

## Out of scope

These are **not** part of this local setup (see upstream `README.md` / `README_TRAIN.md`):

- **Video** inference and **SAM 3.1 multiplex** (`sam3.1_multiplex.pt`)
- **Training / fine-tuning SAM 3** on a 4 GB GPU (needs ~18 GB VRAM for full fine-tune)
- **Ultralytics** MobileSAM wrapper (inference-only there)
- Example **notebooks** (`pip install -e ".[notebooks]"`)

### Training (not on this setup)

| Model | Train on this PC (4 GB)? | Notes |
|-------|--------------------------|-------|
| SAM 3 LoRA | No | **[Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA)** on 16 GB+ cloud GPU — see [`README-LORA-TRAIN.md`](README-LORA-TRAIN.md) |
| SAM 3 full fine-tune | No | [`README_TRAIN.md`](README_TRAIN.md) (`sam3/train/train.py`) on ~18 GB+ VRAM |
| MobileSAM | Yes | Separate project — [MobileSAM-fast-finetuning](https://github.com/KdaiP/MobileSAM-fast-finetuning) |

---

## Further documentation

| Document | Purpose |
|----------|---------|
| [`README.md`](README.md) | Official Meta SAM 3 documentation |
| [`README-LORA-TRAIN.md`](README-LORA-TRAIN.md) | SAM 3 LoRA training (SAM3_LoRA repo, RunPod, billing) |
| [`README_TRAIN.md`](README_TRAIN.md) | Official full fine-tune (`sam3/train/train.py`) |
| [`doc/Action-Plan/01-local-sam3-setup.md`](doc/Action-Plan/01-local-sam3-setup.md) | Task checklist & status |
| [`doc/Architecture/image-inference-pipeline.md`](doc/Architecture/image-inference-pipeline.md) | Pipeline diagram & modules |
| [`doc/Log/003-hf-checkpoints.md`](doc/Log/003-hf-checkpoints.md) | HF repos & checkpoint files |
| [`doc/Log/004-env-and-local-scripts.md`](doc/Log/004-env-and-local-scripts.md) | Script details |
| [`doc/Log/005-implementation-runs.md`](doc/Log/005-implementation-runs.md) | Dated run diary |

---

## Quick reference commands

```powershell
cd E:\Programs\App\sam_3_1
.\.venv\Scripts\Activate.ps1
python scripts/verify_env.py          # config check only
python scripts/run_image_local.py       # download (if needed) + infer + save
```

**Never commit `.env`** — it contains your Hugging Face token.
