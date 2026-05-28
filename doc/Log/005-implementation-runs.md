# 005 — Implementation Run Diary

Append-only. **No secrets.** Record date, phase, command, outcome.

---

## Template

```markdown
### YYYY-MM-DD — Phase X.Y — Short title
- **Command:** `...`
- **Result:** pass | fail
- **Notes:** ...
```

---

## Runs

### 2026-05-28 — Phase 1 — venv + PyTorch
- **Command:** `py -3.12 -m venv .venv` + `pip install torch==2.10.0 torchvision` (cu128)
- **Result:** pass (after ~5–10 min download; avoid parallel pip)
- **Notes:** `torch 2.10.0+cu128`, `cuda True`, GPU `NVIDIA GeForce GTX 1650`

### 2026-05-28 — Phase 2 — editable sam3
- **Command:** `pip install -e .` + `python-dotenv` + `einops`
- **Result:** pass
- **Notes:** `numpy` downgraded `2.4.4` → `1.26.4` per `pyproject.toml`; `sam3==0.1.0`

### 2026-05-28 — Phase 3–4 — verify_env
- **Command:** `python scripts/verify_env.py`
- **Result:** partial
- **Notes:** `HF_TOKEN` set (len 37). `SAM_IMAGE_PATH` points to `test.jpg` but file is **`test.jpeg`** — fix `.env`

### 2026-05-28 — Phase 5 — first inference attempt
- **Command:** `python scripts/run_image_local.py` (with `SAM_IMAGE_PATH` override to `.jpeg`)
- **Result:** fail → fix applied
- **Notes:** Missing `einops` (installed). Missing `triton` on Windows (stub added in `run_image_local.py`). Retry pending.

### 2026-05-28 — Phase 2.2b — Windows extras
- **Command:** `pip install triton-windows<3.7 pycocotools psutil`
- **Result:** pass
- **Notes:** Official `triton` has no Windows wheel; use [triton-windows](https://pypi.org/project/triton-windows/). Added `requirements-windows.txt`.

### 2026-05-28 — Phase 3–4 — verify_env (repeat)
- **Command:** `python scripts/verify_env.py`
- **Result:** pass (config issue remains)
- **Notes:** CUDA OK. `SAM_IMAGE_PATH` still `test.jpg` — user must fix `.env` before Phase 5.

### 2026-05-28 — Phase 5 — inference started, interrupted
- **Command:** `python scripts/run_image_local.py`
- **Result:** interrupted (laptop load)
- **Notes:** HF download of `facebook/sam3` began. Resume when idle; checkpoint may be partial in `%USERPROFILE%\.cache\huggingface\hub`.
