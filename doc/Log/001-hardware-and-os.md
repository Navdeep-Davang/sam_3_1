# 001 — Hardware & OS

**Date:** 2026-05-28  
**Source:** Local `nvidia-smi` / `py -0p` (this session)

## Machine

| Component | Value |
|-----------|--------|
| OS | Windows 10 (build 26200) |
| CPU | Intel Core i7-9750H @ 2.60 GHz |
| GPU | NVIDIA GeForce GTX 1650 |
| VRAM | 4096 MiB (4 GB) |
| System RAM | 16 GB (from prior check) |
| Python (system) | 3.12.5 @ `F:\Program_Files\Python\Python312\python.exe` |
| NVIDIA driver | 555.97 |
| Driver CUDA (reported) | 12.5 |

## Implications for SAM 3

- **Image inference target:** FP16 (~4 GB cited in community; tight on this GPU).
- **Fallback:** INT8 via `torchao` if FP16 OOM.
- **Not targeted:** Real-time video, multiplex 128-object H100 workloads.
- Close other GPU apps before inference (browser, etc.).

## Official vs local CUDA

- Upstream README asks for CUDA **12.6+** and PyTorch **cu128** wheels.
- PyTorch wheels bundle CUDA runtime; driver 12.5 often still works — verify in Phase 1.4.
