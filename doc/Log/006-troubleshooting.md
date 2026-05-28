# 006 — Troubleshooting

Fill when errors occur. Link to phase in [Action Plan](../Action-Plan/01-local-sam3-setup.md).

## Mask PNGs all black but terminal shows `masks=2` and high scores

- Cause on **GTX 1650 (Turing)**: `torch.autocast(..., dtype=float16)` produces **NaN** in `masks_logits` (box scores still look fine).
- Fix: `run_image_local.py` uses **bfloat16** autocast when GPU compute capability `< 8`.
- Masks are saved from `masks_logits` with threshold `> 0.5` (float32 on CPU).
- Overlay looks like the input image when mask pixels are empty (no tint applied).

## `Input type (FloatTensor) and weight type (HalfTensor) should be the same`

- Cause: `model.half()` while `Sam3Processor` passes **float32** images (see `sam3_image_processor.py` transform).
- Fix: use `torch.autocast` for FP16 instead of `model.half()` (`scripts/run_image_local.py`).

## CUDA out of memory (4 GB)

- Close GPU-using apps.
- Use `SAM_PRECISION=fp16`; if still OOM → `int8` + `pip install torchao`.
- Smaller input: processor default resizes to 1008 (upstream); reducing may need code change (not in official API).

## 401 / gated repo

- Accept license on https://huggingface.co/facebook/sam3
- Regenerate token; set `HF_TOKEN` in `.env`
- `hf auth whoami` in venv

## File not found for image

- Check `SAM_IMAGE_PATH` matches extension (`test.jpeg` vs `test.jpg`).

## `NO_VENV` / wrong Python

- Always `.\.venv\Scripts\Activate.ps1` before `pip` / `python`.

## PyTorch CUDA not available

- Reinstall torch with correct index: `cu128` or `cu126`
- Update NVIDIA driver if needed

## `No module named 'triton'` (Windows)

- Official `triton` has **no Windows pip wheel**.
- Image-only: `run_image_local.py` includes a triton import stub (see `doc/Log/004`).
- Video / training: use WSL2 Ubuntu or Linux.

## `No module named 'einops'`

- `pip install einops` in `.venv` (import chain pulls it in; not listed in core `pyproject.toml` deps).

## `PermissionError` on `cublas64_12.dll` during pip install

- Another `pip`/Python process is still installing torch (~2.9 GB). Wait until it finishes, then retry import.
