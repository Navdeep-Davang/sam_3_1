# Image Inference Pipeline (Local)

**Scope:** Static image + text prompt on GTX 1650.  
**Refs:** `doc/Log/002-upstream-sam3-repo.md`, `doc/Log/003-hf-checkpoints.md`

## Flow

```mermaid
flowchart LR
  A[.env HF_TOKEN] --> B[load_env.py]
  B --> C[build_sam3_image_model]
  C --> D[HF: facebook/sam3 sam3.pt]
  D --> E[model.cuda + optional half/int8]
  E --> F[Sam3Processor]
  F --> G[set_image PIL]
  G --> H[set_text_prompt]
  H --> I[masks boxes scores]
```

## Components

| Step | Module | Notes |
|------|--------|-------|
| Auth | `huggingface_hub` | Reads `HF_TOKEN` from env |
| Build | `sam3.model_builder.build_sam3_image_model` | ~848M params |
| Preprocess | `Sam3Processor` | Resize 1008, normalize 0.5 |
| Text | `backbone.forward_text([prompt])` | Short noun phrases work best (README) |
| Output | `_forward_grounding` | `masks`, `boxes`, `scores` |

## What we are NOT loading (Phase 1–5)

- `build_sam3_video_predictor` / `build_sam3_predictor(version="sam3.1")`
- `sam3.1_multiplex.pt`

## Local entrypoint

`scripts/run_image_local.py` — see `doc/Log/004-env-and-local-scripts.md`
