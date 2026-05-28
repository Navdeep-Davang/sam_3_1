# 002 — Upstream SAM 3 Repo (GitHub)

**Date:** 2026-05-28  
**Source:** [facebookresearch/sam3](https://github.com/facebookresearch/sam3) README + local tree `E:\Programs\App\sam_3_1`

## What this repo is

- **SAM 3:** Unified model for detection, segmentation, tracking with text / visual prompts.
- **SAM 3.1 (Mar 2026):** Adds **Object Multiplex** for faster **video** multi-object tracking (~7× at 128 objects on H100). Drop-in code update; separate HF checkpoint for multiplex video.

## Official install requirements (README)

| Requirement | Value |
|-------------|--------|
| Python | ≥ 3.12 |
| PyTorch | ≥ 2.7 (README pins `torch==2.10.0`) |
| CUDA | Compatible GPU, docs say ≥ 12.6 |
| Install | `pip install -e .` after cloning |

**Pinned example:**

```bash
pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Core Python API (image — our scope)

From README / `sam3/model_builder.py` / `sam3/model/sam3_image_processor.py`:

```python
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model()  # HF download: version "sam3" -> sam3.pt
processor = Sam3Processor(model)
state = processor.set_image(pil_image)
output = processor.set_text_prompt(prompt="person", state=state)
# output keys: masks, boxes, scores
```

**Processor details (local code):**

- Default resize: **1008×1008**
- `set_text_prompt(prompt: str, state: Dict)` — must call `set_image` first
- Confidence threshold default: 0.5

## Model size (README)

- ~**848M** parameters (detector + tracker architecture; image path uses detector stack via `build_sam3_image_model`).

## Optional deps (skip for Phase 1–5)

- `[notebooks]`, `[train,dev]`, flash-attn-3, `cc_torch` — not required for static image script.

## Key files in clone

| Path | Role |
|------|------|
| `sam3/model_builder.py` | `build_sam3_image_model`, `download_ckpt_from_hf` |
| `sam3/model/sam3_image_processor.py` | `Sam3Processor` |
| `examples/sam3_image_predictor_example.ipynb` | Official image demo |
| `pyproject.toml` | Package deps |
