# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved
"""
Static-image SAM 3 smoke test using `.env` (HF_TOKEN, SAM_PRECISION, etc.).

Run only inside the project venv:
  .\\.venv\\Scripts\\Activate.ps1
  pip install python-dotenv pillow
  python scripts/run_image_local.py
"""

from __future__ import annotations

import os
import sys
import types
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path


def _stub_triton_if_missing() -> None:
    """Triton has no Windows wheel; image-only path does not call edt_triton at runtime."""
    if "triton" in sys.modules:
        return
    try:
        import triton  # noqa: F401
    except ImportError:
        triton = types.ModuleType("triton")
        triton.__path__ = []  # make it a package for submodules
        language = types.ModuleType("triton.language")
        language.dtype = type("dtype", (), {})
        backends = types.ModuleType("triton.backends")
        compiler = types.ModuleType("triton.backends.compiler")

        def _jit(fn):
            return fn

        triton.jit = _jit
        triton.autotune = lambda *args, **kwargs: (lambda fn: fn)
        triton.language = language
        triton.backends = backends
        backends.compiler = compiler
        sys.modules["triton"] = triton
        sys.modules["triton.language"] = language
        sys.modules["triton.backends"] = backends
        sys.modules["triton.backends.compiler"] = compiler


# Load .env before huggingface_hub / sam3 download
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from load_env import load_project_env, project_root, require_hf_token

load_project_env()
require_hf_token()

# Windows: no triton wheel; disable torch.compile/dynamo before torch import
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_DISABLE", "1")
_stub_triton_if_missing()

import numpy as np
import torch
from PIL import Image

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


def inference_context(device: str, precision: str):
    """Low-precision inference via autocast (Sam3Processor feeds float32 images)."""
    precision = precision.lower().strip()
    if precision == "fp16" and device == "cuda":
        # GTX 1650 (Turing, SM < 8): float16 autocast yields NaN mask logits; bf16 works.
        major = torch.cuda.get_device_properties(0).major
        amp_dtype = torch.bfloat16 if major < 8 else torch.float16
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


def apply_precision(model: torch.nn.Module, precision: str) -> torch.nn.Module:
    precision = precision.lower().strip()
    if precision in ("fp32", "fp16"):
        # fp16: do not call model.half(); processor tensors stay float32
        return model
    if precision == "int8":
        try:
            from torchao.quantization import (
                Int8DynamicActivationInt8WeightConfig,
                quantize_,
            )
        except ImportError as exc:
            raise ImportError(
                "SAM_PRECISION=int8 requires torchao. "
                "Install in venv: pip install torchao"
            ) from exc
        quantize_(model, Int8DynamicActivationInt8WeightConfig())
        return model
    raise ValueError(f"Unknown SAM_PRECISION={precision!r}. Use fp32, fp16, or int8.")


def make_run_output_dir(base_dir: Path) -> Path:
    """Create outputs/<YYYYMMDD_HHMMSS>/ (adds _1, _2, … if same second)."""
    base_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / stamp
    suffix = 0
    while run_dir.exists():
        suffix += 1
        run_dir = base_dir / f"{stamp}_{suffix}"
    run_dir.mkdir(parents=True)
    return run_dir


def _mask_probabilities(output: dict) -> list[np.ndarray]:
    """Use sigmoid logits (float32); bool masks from autocast can save as all-zero."""
    logits = output.get("masks_logits")
    if logits is None:
        logits = output["masks"].float()
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"Expected tensor masks, got {type(logits)}")
    logits = logits.detach().float().cpu()
    return [logits[i].squeeze().numpy() for i in range(logits.shape[0])]


def save_outputs(
    image: Image.Image,
    output: dict,
    out_dir: Path,
    prompt: str,
    *,
    image_path: str = "",
) -> None:
    """Write per-mask PNGs, overlay, and run_info.txt under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in prompt) or "segment"
    scores = output["scores"]
    mask_probs = _mask_probabilities(output)

    if len(mask_probs) == 0:
        note = out_dir / f"{safe}_no_masks.txt"
        note.write_text(f"No masks for prompt={prompt!r}\n", encoding="utf-8")
        (out_dir / "run_info.txt").write_text(
            f"folder={out_dir.name}\n"
            f"prompt={prompt!r}\n"
            f"image={image_path}\n"
            f"masks=0\n",
            encoding="utf-8",
        )
        print(f"outputs: {out_dir.resolve()} ({note.name})")
        return

    img_np = np.array(image, dtype=np.uint8)
    overlay = img_np.astype(np.float32)
    palette = [
        (255, 0, 0),
        (0, 200, 0),
        (0, 128, 255),
        (255, 200, 0),
        (200, 0, 255),
    ]

    for i, prob in enumerate(mask_probs):
        mask = prob > 0.5
        score = float(scores[i].detach().float().cpu().item())
        mask_path = out_dir / f"{safe}_mask_{i}_score{score:.3f}.png"
        Image.fromarray((mask.astype(np.uint8) * 255), mode="L").save(mask_path)
        print(f"  mask {i}: {int(mask.sum())} foreground pixels")
        color = np.array(palette[i % len(palette)], dtype=np.float32)
        for c in range(3):
            overlay[:, :, c] = np.where(
                mask,
                0.6 * color[c] + 0.4 * overlay[:, :, c],
                overlay[:, :, c],
            )

    overlay_path = out_dir / f"{safe}_overlay.png"
    Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(overlay_path)

    info_path = out_dir / "run_info.txt"
    info_path.write_text(
        f"folder={out_dir.name}\n"
        f"prompt={prompt!r}\n"
        f"image={image_path}\n"
        f"masks={len(mask_probs)}\n",
        encoding="utf-8",
    )

    print(f"outputs saved to: {out_dir.resolve()}")
    for path in sorted(out_dir.iterdir()):
        print(f"  {path.name}")


def main() -> None:
    device = os.environ.get("SAM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    precision = os.environ.get("SAM_PRECISION", "fp16")
    image_path = os.environ.get("SAM_IMAGE_PATH", "")
    prompt = os.environ.get("SAM_TEXT_PROMPT", "person")
    checkpoint_path = os.environ.get("SAM_CHECKPOINT_PATH") or None
    load_from_hf = os.environ.get("SAM_LOAD_FROM_HF", "1").strip() not in (
        "0",
        "false",
        "False",
    )

    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(
            f"SAM_IMAGE_PATH must point to an image file. Got: {image_path!r}"
        )

    print(f"device={device} precision={precision} load_from_HF={load_from_hf}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"VRAM total: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB"
        )

    model = build_sam3_image_model(
        device=device,
        checkpoint_path=checkpoint_path,
        load_from_HF=load_from_hf and checkpoint_path is None,
    )
    model = apply_precision(model, precision)

    processor = Sam3Processor(model)
    image = Image.open(image_path).convert("RGB")
    with inference_context(device, precision):
        state = processor.set_image(image)
        output = processor.set_text_prompt(prompt, state)

    n_masks = len(output["masks"])
    print(f"prompt={prompt!r} masks={n_masks}")
    if n_masks:
        print(f"top scores: {output['scores'][:3]}")

    base_out = Path(
        os.environ.get("SAM_OUTPUT_DIR", str(project_root() / "outputs"))
    )
    run_dir = make_run_output_dir(base_out)
    print(f"run folder: {run_dir.name}")
    save_outputs(image, output, run_dir, prompt, image_path=image_path)


if __name__ == "__main__":
    main()
