# 003 — Hugging Face Checkpoints

**Date:** 2026-05-28  
**Sources:** [facebook/sam3](https://huggingface.co/facebook/sam3), [facebook/sam3.1](https://huggingface.co/facebook/sam3.1), `sam3/model_builder.py`

## Auth

- **Gated** models — accept license on HF website + valid token.
- Env var: **`HF_TOKEN`** ([docs](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables)).
- Token type: single **User Access Token** (`hf_...`), Read permission sufficient.

## Two repos (do not confuse)

| Repo | Used by | Main weight file | Our phase |
|------|---------|------------------|-----------|
| `facebook/sam3` | `build_sam3_image_model()` default | `sam3.pt` | **Phase 3–5** |
| `facebook/sam3.1` | `build_sam3_predictor(version="sam3.1")`, multiplex video | `sam3.1_multiplex.pt` (~3.5 GB) | Deferred (Phase 7) |

## `download_ckpt_from_hf(version)` (local code)

```text
version "sam3"   -> repo facebook/sam3,   file sam3.pt + config.json
version "sam3.1" -> repo facebook/sam3.1, file sam3.1_multiplex.pt + config.json
```

**Image builder** (`build_sam3_image_model`) calls `download_ckpt_from_hf(version="sam3")` when `load_from_HF=True` and no `checkpoint_path`.

## SAM 3.1 blog vs image work

- [SAM 3.1 blog](https://ai.meta.com/blog/segment-anything-model-3/): multiplex improves **video** throughput (16→32 FPS on H100 for medium object counts).
- Image detection weights for concept segmentation remain tied to **SAM 3** checkpoint unless Meta adds a separate image-only 3.1 weight (HF `sam3.1` listing shows multiplex only).

## Download cache

- Default: `%USERPROFILE%\.cache\huggingface\hub`
- Optional override: `HF_HOME`, `HF_HUB_CACHE` in `.env`
