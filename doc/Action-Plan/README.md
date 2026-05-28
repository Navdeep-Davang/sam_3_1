# Action Plan Index

Master plan for **local SAM 3 static-image inference** on this machine (GTX 1650 4 GB).

**Start here for setup & usage:** [`README-LOCAL-SETUP.md`](../../README-LOCAL-SETUP.md) (how `.env`, HF download, and scripts work).

**LoRA training (cloud GPU):** [`README-LORA-TRAIN.md`](../../README-LORA-TRAIN.md) — [Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA), RunPod, billing.

| Doc | Purpose |
|-----|---------|
| [01-local-sam3-setup.md](./01-local-sam3-setup.md) | Tasks / subtasks with status |
| [../Log/README.md](../Log/README.md) | Short knowledge logs (avoid context blow-up) |
| [../Architecture/image-inference-pipeline.md](../Architecture/image-inference-pipeline.md) | Local inference flow |

**Rules**

- Update task status in `01-local-sam3-setup.md` as work completes.
- Append run results to `../Log/005-implementation-runs.md` (never paste secrets).
- Source of truth: upstream [facebookresearch/sam3](https://github.com/facebookresearch/sam3), not guesses.

**Current focus:** Phase 1 → Phase 5 (image-only; no video multiplex yet).
