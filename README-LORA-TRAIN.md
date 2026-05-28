# SAM 3 LoRA training (custom datasets)

Guide for **parameter-efficient fine-tuning** of SAM 3 on custom image datasets (e.g. roof / obstacle-free area segmentation). Intended for **cloud GPUs** (RunPod + Cursor Remote-SSH), not the local 4 GB GTX 1650 setup.

**Related docs:** [`README-LOCAL-SETUP.md`](README-LOCAL-SETUP.md) (local inference) · [`README_TRAIN.md`](README_TRAIN.md) (Meta full fine-tune)

---

## Which training path?

| Approach | Repo | Min VRAM (typical) | Checkpoint size | Text prompts after train |
|----------|------|--------------------|-----------------|-------------------------|
| **LoRA (recommended)** | [Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA) | ~16 GB | ~10–50 MB adapters | Yes |
| Full fine-tune | This repo — [`sam3/train/train.py`](sam3/train/train.py) | ~18–80 GB | ~3 GB full weights | Yes |
| MobileSAM (local PC) | [KdaiP/MobileSAM-fast-finetuning](https://github.com/KdaiP/MobileSAM-fast-finetuning) | ~4 GB | Small | No (click/box prompts) |

For aerial roof imagery with text prompts like `"obstacle free roof area"`, use **SAM3_LoRA on a 16 GB+ cloud GPU**. Keep annotation and smoke tests on your PC; train on RunPod.

---

## Primary reference: SAM3_LoRA

**Repository:** [https://github.com/Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA)

Community LoRA framework for SAM 3 image segmentation. It is **separate from** this Meta upstream repo but builds on the same `facebook/sam3` weights.

| What it provides | Details |
|------------------|---------|
| Train script | `train_sam3_lora_native.py` |
| Inference | `infer_sam.py` (text prompts, NMS) |
| Config | YAML under `configs/` (e.g. `full_lora_config.yaml`, light configs for &lt;24 GB) |
| Dataset format | **COCO** — images + `_annotations.coco.json` per split |
| Multi-GPU | `--device 0 1 2 3` (DDP) |
| Validation | `validate_sam3_lora.py` (mAP / cgF1 after training) |

**Upstream dependencies:**

- Base model: [facebookresearch/sam3](https://github.com/facebookresearch/sam3) (same family as this repo)
- HF weights: [facebook/sam3](https://huggingface.co/facebook/sam3) — accept license + `HF_TOKEN`
- Also used by: [Joey-S-Liu/MedSAM3](https://github.com/Joey-S-Liu/MedSAM3) (medical LoRA example built on SAM3_LoRA)

**Clone on your RunPod pod** (not required inside `sam_3_1` unless you prefer one monorepo):

```bash
cd /workspace
git clone https://github.com/Sompote/SAM3_LoRA.git
cd SAM3_LoRA
pip install -e .
hf auth login   # or export HF_TOKEN=...
```

---

## Dataset layout (roof / carpet example)

Export masks from Canva/Adobe as polygons or binary masks, then convert to **COCO** for SAM3_LoRA:

```text
data/
├── train/
│   ├── roof_001.jpg
│   ├── roof_002.jpg
│   └── _annotations.coco.json
└── valid/                      # optional but recommended
    ├── roof_010.jpg
    └── _annotations.coco.json
```

Example categories for rooftop work:

| `category_id` | `name` | Use for |
|---------------|--------|---------|
| 1 | `roof` | Full roof footprint |
| 2 | `clear_roof_area` | Obstacle-free install zone (“carpet”) |

See the [SAM3_LoRA Quick Start](https://github.com/Sompote/SAM3_LoRA#quick-start) for the full COCO JSON schema (polygons or RLE).

Sync `data/` from your PC via git, `scp`, or RunPod Cloud Sync — keep it under **`/workspace`** so it survives pod **Stop**.

---

## Training workflow (RunPod + Cursor)

1. **Local PC (Cursor):** annotate images, prepare COCO JSON, commit/push or upload dataset.
2. **RunPod:** deploy pod with **≥16 GB VRAM** (e.g. RTX 4090, A4000), **SSH Terminal Access** enabled, volume disk ≥50 GB.
3. **Cursor → Remote-SSH:** connect to the pod ([RunPod IDE docs](https://docs.runpod.io/pods/configuration/connect-to-ide)).
4. **On pod:**

```bash
export HF_HOME=/workspace/.cache/huggingface

cd /workspace/SAM3_LoRA
# Edit configs/full_lora_config.yaml: data paths, categories, output_dir, batch_size, rank

python3 train_sam3_lora_native.py --config configs/full_lora_config.yaml
```

5. **Inference with trained LoRA:**

```bash
python3 infer_sam.py \
  --config configs/full_lora_config.yaml \
  --image /workspace/data/test/roof_001.jpg \
  --prompt "clear roof area" \
  --output /workspace/outputs/pred.png
```

6. **Copy adapters home** (`scp` / git / Cloud Sync). LoRA weights are small (~10–50 MB).

**OOM on 16 GB:** use a light config from SAM3_LoRA (`rank: 4`, `batch_size: 1`) — see their [troubleshooting](https://github.com/Sompote/SAM3_LoRA#troubleshooting).

**Full fine-tune instead:** stay in this repo and follow [`README_TRAIN.md`](README_TRAIN.md) on a much larger GPU; not feasible on 4 GB or typical 16 GB LoRA boxes for full weights.

---

## Where to put files on the pod

Everything you want after **Stop** must live under **`/workspace`** (volume disk):

```text
/workspace/
├── SAM3_LoRA/                 # cloned LoRA repo
├── sam_3_1/                   # optional — this repo for local-style inference scripts
├── data/roof/                 # COCO dataset
├── .cache/huggingface/        # sam3.pt (~3 GB) — set HF_HOME here
└── outputs/                   # LoRA checkpoints + inference PNGs
```

| Storage (RunPod) | Path | Stop pod | Terminate pod |
|------------------|------|----------|---------------|
| Container disk | outside `/workspace` | Erased | Erased |
| Volume disk | `/workspace` | **Kept** | Deleted |
| Network volume | `/workspace` if attached | Kept | **Kept** |

Official refs: [Storage options](https://docs.runpod.io/pods/storage) · [Manage Pods](https://docs.runpod.io/pods/manage-pods)

---

## RunPod billing & storage (official)

Sources: [Pods pricing](https://docs.runpod.io/pods/pricing) · [Billing overview](https://docs.runpod.io/accounts-billing/billing)

### GPU compute

- Billed **per second** while the pod is **running**.
- **Stop** releases the GPU and stops compute charges.
- Example: **17 minutes** at **$0.10/hr** → `(17 ÷ 60) × 0.10 ≈ $0.03` (~3 cents).
- To **deploy** a new pod you need at least **1 hour’s worth of credits** for that GPU config (even for short runs).
- No ingress/egress fees. Default spend cap: **$80/hour** (contact support to raise).

### Storage (separate from GPU)

| Storage type | Running pod | Stopped pod | Notes |
|--------------|-------------|-------------|-------|
| Container disk | $0.10/GB/month | Not charged | Temporary; erased on stop |
| Volume disk (`/workspace`) | $0.10/GB/month | $0.20/GB/month | Kept until pod **terminated** |
| Network volume (&lt;1 TB) | $0.07/GB/month | $0.07/GB/month | Survives pod deletion |

Storage for container/volume disks is also billed per second. RunPod is **not** long-term backup — copy checkpoints to your PC.

### Stop vs terminate

| Action | GPU cost | `/workspace` data |
|--------|----------|-------------------|
| **Stop** | Stops | Preserved on same pod |
| **Start** again | Per-second billing resumes | Still there |
| **Terminate** | Stops | **Deleted** (unless network volume) |

You do **not** need to re-download `sam3.pt` before **Stop** if `HF_HOME=/workspace/.cache/huggingface`. **Do** back up LoRA weights before **Terminate**.

---

## Quick cost habits

| Situation | Action |
|-----------|--------|
| Done for the day | **Stop** pod — ~$0 GPU, small storage charge |
| Done for weeks | Download checkpoints → **Terminate** pod |
| Long pause with large dataset | Network volume or sync to S3/Drive |

---

## Further reading

| Document | Purpose |
|----------|---------|
| [Sompote/SAM3_LoRA](https://github.com/Sompote/SAM3_LoRA) | LoRA train/infer scripts, configs, COCO format |
| [`README_TRAIN.md`](README_TRAIN.md) | Meta official full fine-tune (`sam3/train/train.py`) |
| [`README-LOCAL-SETUP.md`](README-LOCAL-SETUP.md) | Local 4 GB inference with `scripts/run_image_local.py` |
| [RunPod + Cursor SSH](https://docs.runpod.io/pods/configuration/connect-to-ide) | Remote-SSH setup |
