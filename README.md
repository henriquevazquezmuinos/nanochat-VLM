# 🧠 nanochat-VLM

### A minimal Vision-Language Model trained end-to-end in the spirit of Karpathy’s **[nanochat](https://github.com/karpathy/nanochat)**


**nanochat-VLM** extends the original **nanochat** idea toward multimodality: training a small but complete **Vision-Language Model (VLM)** with the same philosophy—minimal code, full ownership, and clear learning value (hopefully with similar cost of training).

The **primary goal** of this repo is to **train a VLM end-to-end using nanochat-style scripts** (tokenizer → LM → multimodal training), not just to demo inference.
A small set of notebooks is included as a **secondary, exploratory path** to understand and validate VLM components in isolation.

This project is designed for **learning, research, and hackability**, not scale.

![VLM architecture: image patches through a frozen vision encoder and trained projector, fused with text tokens into the nanochat GPT decoder](assets/vlm_architecture.png)

---

## 🚀 Goals

* Rebuild the **core nanochat LLM pipeline** (tokenization → transformer → training).
* Extend it to a **Vision-Language Model** using a vision encoder + fusion.
* Train the model **script-first**, nanochat-style (not notebook-first).
* Keep the system transparent, minimal, and easy to modify.
* Enable experimentation on limited compute (single GPU or small server).

---

## 📚 Learning & Training Milestones

### Primary Path (Main Objective)

1. **Tokenizer (Text)**

   * Train and evaluate a BPE tokenizer on large-scale text.
   * Cache and reuse tokenizer artifacts across machines.

2. **Base Language Model (Text-only)**

   * Train a GPT-style decoder-only transformer from scratch.
   * Validate with loss curves and standard benchmarks.

3. **Vision Encoder Integration**

   * Add a pretrained vision encoder (CLIP / ViT).
   * Project visual features into the LM embedding space.

4. **Multimodal Training**

   * Fuse image tokens with text tokens.
   * Train a VLM end-to-end (nanochat-style scripts).

5. **Multimodal Chat & Evaluation**

   * Enable image + text chat.
   * Evaluate on small VLM datasets (captioning, VQA-style tasks).

### Secondary Path (Notebooks – Supporting, Not Primary)

A small set of notebooks is provided in
👉 **[notebooks/](https://github.com/Masoudjafaripour/nanochat-VLM/tree/main/notebooks)**:

* `ch1-vlm-tokenizer-training.ipynb` — vision tokenization / patch embeddings
* `ch2_vlm_projector.ipynb` — projecting vision embeddings into LM embedding space
* `ch3_vlm_fusion.ipynb` — fusing image + text tokens, attention masks
* `ch4_vlm_forward.ipynb` — full multimodal forward pass (inference only)
* `ch5_vlm_train_minimal.ipynb` — first learning step, training only the projector
* `ch6_vlm_generation.ipynb` — multimodal generation / qualitative evaluation

These notebooks **do not replace** the main training pipeline and are **not the primary goal** of the project. They exist to support understanding and correctness before scaling training.

---

## 🧠 Algorithm / Pipeline

**1. Tokenizer.** A byte-level BPE tokenizer (via [`rustbpe`](rustbpe/), a small Rust training routine, exported for fast inference through `tiktoken`/HuggingFace `tokenizers`) trained directly on the pretraining corpus. Special tokens (`<|bos|>`, `<|user_start|>`, `<|assistant_start|>`, `<|image|>`, …) are reserved up front in [`nanochat_vlm/tokenizer_vlm.py`](nanochat_vlm/tokenizer_vlm.py) so the same vocabulary can later carry image placeholders.

**2. Base language model.** A GPT-style decoder-only Transformer ([`nanochat_vlm/gpt.py`](nanochat_vlm/gpt.py)) with: rotary embeddings (no learned positional embeddings), QK-norm, untied input/output embeddings, ReLU² MLP activation, bias-free linear layers, parameter-free RMSNorm, Group-Query Attention, sliding-window attention, and value embeddings. Optimized with a mix of **Muon** (hidden matrices) and **AdamW** (embeddings/scalars) via [`nanochat_vlm/optim.py`](nanochat_vlm/optim.py). Data is streamed from ClimbMix parquet shards ([`nanochat_vlm/dataset.py`](nanochat_vlm/dataset.py), [`nanochat_vlm/dataloader.py`](nanochat_vlm/dataloader.py)).

**3. Vision → language bridge (in progress).** A pretrained vision encoder (CLIP/ViT/DINO) produces patch embeddings, which a linear/MLP **projector** maps into the LM's embedding space. Image tokens are prepended to the text sequence (`[IMG]* + text`) with a matching attention mask, so the frozen (or fine-tuned) LM attends over both modalities jointly. This is currently developed and validated in the `notebooks/` (secondary path) before being promoted into `src/` training scripts.

**4. Training stages** (nanochat-style): tokenizer training → base pretraining → (planned) vision-projector alignment → (planned) multimodal fusion training → (planned) chat SFT / eval. Model size scales with a single `depth` knob (`model_dim = depth * 64`, heads/layers derived from it), so the same scripts run a tiny CPU-sized model or a large multi-GPU model.

---

## 🧩 Folder Structure

```
nanochat-VLM/
├── dev/                      # experiments, data prep, and utilities
├── nanochat_vlm/             # core library
│   ├── tokenizer.py          # RustBPE-backed tokenizer wrapper (train/save/load/encode/decode)
│   ├── tokenizer_vlm.py      # VLM special tokens (incl. <|image|>)
│   ├── vocab_expand.py       # append-only tokenizer + wte/lm_head/value_embeds expansion
│   ├── vision.py             # dummy patch encoder, frozen CLIP tower, preprocessing
│   ├── vlm_data.py           # image-prefix fusion targets, datasets, chat prompts
│   ├── vlm_datasets.py       # streaming COCO captions / Flickr30k loaders
│   ├── vlm_inference.py      # shared pipeline loading, prefixing, caption generation
│   ├── vlm_eval.py           # caption loss, ablations, captioning, retrieval evals
│   ├── vlm_metrics.py        # BLEU-4, CIDEr-D, exact-match, diagnostics
│   ├── dataset.py            # ClimbMix parquet shard download + iteration
│   ├── dataloader.py         # distributed token data loader
│   ├── gpt.py                # GPT model definition (rotary, QK-norm, GQA, sliding window, ...)
│   ├── optim.py              # combined Muon + AdamW optimizer
│   ├── flash_attention.py    # FA3 with SDPA fallback
│   ├── fp8.py                # optional FP8 training path
│   ├── engine.py             # inference/generation engine
│   ├── core_eval.py          # CORE benchmark evaluation
│   ├── loss_eval.py          # bits-per-byte loss evaluation
│   ├── checkpoint_manager.py # save/load checkpoints
│   ├── common.py             # device/DDP setup, logging, base-dir helpers
│   ├── configurator.py       # lightweight CLI-arg override helper
│   └── report.py             # writes markdown run reports
├── rustbpe/                  # Rust BPE tokenizer trainer (built via maturin)
├── src/                      # training & evaluation entry points (primary path)
│   ├── tok_train.py          # tokenizer training
│   ├── tok_eval.py           # tokenizer evaluation
│   ├── base_train.py         # text-only LM pretraining
│   ├── base_eval.py          # CORE benchmark evaluation of a trained model
│   ├── vlm_expand.py         # append vision tokens and expand a checkpoint
│   ├── vlm_align.py          # projector-only alignment on captions
│   ├── vlm_generate.py       # caption real images with a trained adapter
│   └── vlm_eval.py           # held-out evaluation CLI (loss, ablations, metrics, retrieval)
├── notebooks/                # secondary, exploratory VLM notebooks (see above)
├── speedrun.sh                # reference end-to-end nanochat run script (upstream nanochat paths; see note below)
└── README.md                  # project overview
```

> **Status note:** the core `nanochat_vlm/` modules track the upstream [`nanochat`](https://github.com/karpathy/nanochat) implementation, with VLM-specific patches for continuous image prefixes. The VLM pipeline lives in `src/vlm_*.py`; `speedrun.sh` is carried over from upstream nanochat and still references its original module layout (`scripts.*`, `nanochat.*`). Use the commands below (`src.*`, `nanochat_vlm.*`) instead.

---

## 🛠️ Setup

```bash
# create the environment and install dependencies with uv
uv sync --extra cpu   # or: uv sync --extra gpu

# build the Rust BPE tokenizer (requires the Rust toolchain: https://rustup.rs)
uv run maturin develop --release --manifest-path rustbpe/Cargo.toml
```

If you prefer plain pip:

```bash
python -m venv vlm-venv
source vlm-venv/bin/activate      # macOS/Linux
# .\vlm-venv\Scripts\Activate.ps1   # Windows

pip install torch wandb pyarrow pandas requests tiktoken tokenizers jinja2 psutil pyyaml maturin \
    transformers huggingface_hub pillow fsspec aiohttp numpy

maturin develop --release --manifest-path rustbpe/Cargo.toml
```

By default all caches/checkpoints/data go to `~/.cache/nanochat` (override with the `NANOCHAT_BASE_DIR` env var).

When using uv, keep the same extra when running commands, e.g. `uv run --extra cpu python -m src.base_train ...` or `uv run --extra gpu ...`.

---

## ▶️ How to Run

```bash
# 1) Download a few ClimbMix shards (-n -1 downloads all 6542)
python -m nanochat_vlm.dataset -n 8

# 2) Train the tokenizer on ~2B characters
python -m src.tok_train --max_chars=2000000000
python -m src.tok_eval

# 3) Pretrain the base language model
# GPU (single node, e.g. 8xH100):
uv run --extra gpu torchrun --standalone --nproc_per_node=8 -m src.base_train --depth=20

# CPU / Apple Silicon (tiny smoke-test model):
# TORCH_COMPILE_DISABLE=1 avoids requiring a local C++ compiler for the fused optimizer.
TORCH_COMPILE_DISABLE=1 uv run --extra cpu python -m src.base_train --depth=4 \
    --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 \
    --core-metric-every=-1 --total-batch-size=512 --num-iterations=20

# 4) Evaluate the trained base model on CORE benchmarks
uv run --extra cpu python -m src.base_eval --max-per-task 100
```

**Vision-Language exploration (secondary path):** open the notebooks in order —
`ch1` → `ch2` → `ch3` → `ch4` → `ch5` → `ch6` in [`notebooks/`](notebooks/) — to walk through vision tokenization, projector training, fusion, forward pass, minimal training, and generation.

---

## 🖼️ VLM adapter on an existing text checkpoint

The VLM path reuses a trained text-only checkpoint by **appending** vision special tokens
and growing only the token embedding and output head. Old token ids and old-vocab logits
are preserved exactly (see `test/test_vocab_expand.py`).

```bash
# 1) Append <|image|> to the tokenizer and grow wte/lm_head of a checkpoint.
#    The original tokenizer and checkpoint are never overwritten.
python -m src.vlm_expand \
    --checkpoint-dir ~/.cache/nanochat/base_checkpoints \
    --model-tag d20 \
    --tokenizer-dir ~/.cache/nanochat/tokenizer \
    --out-tokenizer-dir ~/.cache/nanochat/tokenizer_vlm \
    --out-checkpoint-dir ~/.cache/nanochat/base_checkpoints/d20_vlm

# 2) Projector-only alignment on real COCO captions (or --dataset flickr30k).
#    Use --vision_model clip for the frozen CLIP ViT-B/32 tower.
python -m src.vlm_align \
    --checkpoint_dir=~/.cache/nanochat/base_checkpoints \
    --model_tag=d20_vlm \
    --tokenizer_dir=~/.cache/nanochat/tokenizer_vlm \
    --dataset=coco --dataset_split=train \
    --vision_model=clip \
    --num_iterations=2000

# 3) Caption real images.
python -m src.vlm_generate \
    --checkpoint-dir ~/.cache/nanochat/base_checkpoints --model-tag d20_vlm \
    --tokenizer-dir ~/.cache/nanochat/tokenizer_vlm \
    --adapter ~/.cache/nanochat/vlm_checkpoints/d20_vlm_projector/adapter_002000.pt \
    --vision-model clip --dataset coco --split test --index 0

# Batch captioning + BLEU-4 / exact-match on the first 50 test images
python -m src.vlm_generate ... --dataset coco --split test --limit 50

# Single local image
python -m src.vlm_generate ... --image path/to/photo.jpg
```

Notes:

* **Datasets.** `coco` and `flickr30k` stream images and captions from HuggingFace
  parquet mirrors (`Multimodal-Fatima/COCO_captions_*`, `nlphuji/flickr30k`), so no
  full download is needed. Set `HF_TOKEN` for higher rate limits. Splits are
  `train` / `val` / `test`.
* **Checkpoint metadata.** If `meta_*.json` is missing, the model config is inferred
  from the weights. Attention head count cannot be recovered from weights, so override
  it with `--n-head` / `--n-kv-head` when the checkpoint does not follow nanochat's
  `n_head = ceil(model_dim / 128)` rule. Truncated checkpoint files fail with a clear
  error.
* **Adapter packaging.** Alignment writes `adapter_*.pt` plus a sibling `meta_*.json`
  in `~/.cache/nanochat/vlm_checkpoints/<tag>_projector/`. `vlm_generate` reads the
  vision config from that metadata automatically.
* **Fusion.** Image patches are projected into the LM embedding space and prepended as
  a continuous prefix (`image_start`, patch embeddings, `image_end`) before the text
  tokens. No per-patch vocabulary tokens are used.

### Evaluating the adapter

`src/vlm_eval.py` reports caption loss and bits-per-byte, image ablations, captioning
metrics, and caption-likelihood retrieval on held-out data.

```bash
# Caption loss + bpb on COCO val
python -m src.vlm_eval \
  --checkpoint-dir ~/.cache/nanochat/base_checkpoints --model-tag d20_vlm \
  --tokenizer-dir ~/.cache/nanochat/tokenizer_vlm \
  --adapter ~/.cache/nanochat/vlm_checkpoints/d20_vlm_projector/adapter_002000.pt \
  --vision-model clip \
  --task caption_loss --dataset coco --split val --limit 500

# Ablations: correct vs no image vs blank/noise/blur/crop/occlusion/flip vs shuffled
# image vs random adapter. Reports image_gain and instance_gain.
python -m src.vlm_eval ... --task ablations

# Captioning: BLEU-4, CIDEr-D, exact match, empty/repetition rates, shuffled control
python -m src.vlm_eval ... --task captioning --limit 500

# Retrieval R@1/5/10 via caption likelihood (start small, it is quadratic)
python -m src.vlm_eval ... --task retrieval --retrieval-limit 50

# Everything, with JSON + Markdown reports
python -m src.vlm_eval ... --task all --limit 200 --retrieval-limit 50 \
  --output eval/coco_test.json
```

`image_gain = loss(no_image) - loss(correct)` and
`instance_gain = loss(shuffled_image) - loss(correct)`. A working adapter should have
both positive; a random adapter or an ignored image gives an `instance_gain` near zero.
The same command works with `--dataset flickr30k` for cross-dataset evaluation.

---

## ⚙️ License

MIT License
Copyright (c) 2025 Masoud Jafaripour
Based on work by Andrej Karpathy (nanochat, MIT License)

---

### 🌟 Vision

Train a **small but real VLM**, end-to-end, with code simple enough to understand and modify—
**multimodality made teachable, not magical.**
