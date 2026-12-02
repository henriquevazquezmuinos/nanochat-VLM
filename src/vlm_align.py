"""Projector-only VLM alignment on a text-only nanochat checkpoint."""

import json
import os
import sys
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.checkpoint_manager import load_model_from_dir
from nanochat_vlm.common import (
    DummyWandb,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
    print0,
    print_banner,
)
from nanochat_vlm.gpt import GPT, GPTConfig
from nanochat_vlm.projector import ImagePrefixAdapter
from nanochat_vlm.tokenizer import get_tokenizer
from nanochat_vlm.vlm_data import (
    JsonlImageCaptionDataset,
    SyntheticImageCaptionDataset,
    build_model_ids,
    build_targets,
    combine_prefix_and_text,
    pad_text_batch,
    render_text_example,
)
from nanochat_vlm.vlm_datasets import HFImageCaptionIterable
from nanochat_vlm.vision import build_vision_encoder, freeze_module

print_banner()

# -----------------------------------------------------------------------------
# User settings
run = "dummy"
device_type = ""
checkpoint_dir = ""
model_tag = ""
checkpoint_step = -1
sequence_len = 0
tokenizer_dir = ""
data_dir = ""
dataset = "synthetic"
dataset_split = "train"
dataset_max_items = 0
caption_mode = "random"
output_dir = ""
prompt = "Describe the image."
depth = 4
max_seq_len = 512
device_batch_size = 2
num_iterations = 20
learning_rate = 1e-3
weight_decay = 0.0
grad_clip = 1.0
log_every = 1
save_every = -1
seed = 42
vision_model = "dummy"
vision_model_name = ""
vision_dim = 512
patch_size = 16
image_size = 224
max_text_len = 256
synthetic_size = 64
num_workers = 0

config_keys = [k for k, v in globals().items() if not k.startswith("_") and isinstance(v, (int, float, bool, str))]
exec(open(os.path.join("nanochat_vlm", "configurator.py")).read())
user_config = {k: globals()[k] for k in config_keys}

# -----------------------------------------------------------------------------
# Compute init
device_type = autodetect_device_type() if device_type == "" else device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()

if run == "dummy" or not master_process:
    wandb_run = DummyWandb()
else:
    import wandb
    wandb_run = wandb.init(project="nanochat-vlm", name=run, config=user_config)

torch.manual_seed(seed)

# -----------------------------------------------------------------------------
# Load the expanded checkpoint or build a tiny random smoke-test model
if checkpoint_dir:
    step = None if checkpoint_step < 0 else checkpoint_step
    model, tokenizer, meta = load_model_from_dir(
        checkpoint_dir,
        device,
        phase="train",
        model_tag=model_tag or None,
        step=step,
        tokenizer_dir=tokenizer_dir or None,
        sequence_len=sequence_len or None,
    )
else:
    tokenizer = get_tokenizer(tokenizer_dir or None)
    vocab_size = tokenizer.get_vocab_size()
    num_layers = depth
    model_dim = depth * 64
    num_heads = max(1, (model_dim + 127) // 128)
    model_config = GPTConfig(
        sequence_len=max_seq_len,
        vocab_size=vocab_size,
        n_layer=num_layers,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
    )
    with torch.device("meta"):
        model = GPT(model_config)
    model.to_empty(device=device)
    model.init_weights()
    model.init_output_weights()
    meta = {"model_config": model_config.__dict__}

tokenizer_dir = tokenizer_dir or meta.get("tokenizer_dir", "")
print0(f"Loaded tokenizer from {tokenizer_dir or 'default'}")
print0(f"Vocab size: {tokenizer.get_vocab_size():,}")

for param in model.parameters():
    param.requires_grad_(False)
model.eval()

# -----------------------------------------------------------------------------
# Frozen vision encoder and trainable image-prefix adapter
vision_encoder = build_vision_encoder(
    vision_model,
    vision_dim=vision_dim,
    patch_size=patch_size,
    image_size=image_size,
    model_name=vision_model_name or None,
).to(device)
freeze_module(vision_encoder)
vision_dim = vision_encoder.vision_dim
image_size = vision_encoder.image_size
patch_size = getattr(vision_encoder, "patch_size", patch_size)

adapter = ImagePrefixAdapter(vision_dim, model.config.n_embd).to(device)
optimizer = torch.optim.AdamW(
    adapter.parameters(),
    lr=learning_rate,
    betas=(0.9, 0.95),
    weight_decay=weight_decay,
)
print0(f"Vision encoder: {vision_model} ({type(vision_encoder).__name__}), dim {vision_dim}")
print0(f"Image size: {image_size}, patch size: {patch_size}")
print0(f"Image prefix length: {vision_encoder.num_patches + 2}")
print0(f"Trainable adapter parameters: {sum(p.numel() for p in adapter.parameters()):,}")
print0(f"Frozen LM parameters: {sum(p.numel() for p in model.parameters()):,}")

# -----------------------------------------------------------------------------
# Data
if dataset == "synthetic" and data_dir:
    data = JsonlImageCaptionDataset(
        os.path.join(data_dir, "manifest.jsonl"),
        image_size=image_size,
        prompt=prompt,
    )
elif dataset == "synthetic":
    data = SyntheticImageCaptionDataset(
        size=synthetic_size,
        image_size=image_size,
        prompt=prompt,
    )
else:
    data = HFImageCaptionIterable(
        dataset,
        split=dataset_split,
        image_size=image_size,
        max_items=dataset_max_items,
        shard=ddp_rank,
        num_shards=ddp_world_size,
        seed=seed,
        prompt=prompt,
        caption_mode=caption_mode,
    )
loader = DataLoader(
    data,
    batch_size=device_batch_size,
    shuffle=dataset == "synthetic" and not data_dir,
    drop_last=False,
    collate_fn=list,
    num_workers=num_workers,
)
print0(f"Dataset: {dataset}/{dataset_split if dataset != 'synthetic' else 'synthetic'}")


def infinite_loader(data_loader):
    while True:
        for batch in data_loader:
            yield batch


data_iter = infinite_loader(loader)

if not output_dir:
    tag = model_tag or f"d{depth}"
    output_dir = os.path.join(get_base_dir(), "vlm_checkpoints", f"{tag}_projector")

# -----------------------------------------------------------------------------
# Training loop
smooth_loss = 0.0
ema_beta = 0.9
adapter.train()
for step in range(num_iterations):
    samples = next(data_iter)
    images = torch.stack([sample["image"] for sample in samples]).to(device)
    conversations = [sample["conversation"] for sample in samples]
    text_examples = [
        render_text_example(tokenizer, conversation, max_tokens=max_text_len)
        for conversation in conversations
    ]
    text_ids, text_mask = pad_text_batch(tokenizer, text_examples)
    text_ids = text_ids.to(device)
    text_mask = text_mask.to(device)

    with autocast_ctx:
        with torch.no_grad():
            vision_feats = vision_encoder(images)
        image_prefix = adapter(vision_feats)
        inputs_embeds = combine_prefix_and_text(model, image_prefix, text_ids)
        model_ids = build_model_ids(tokenizer, text_ids, image_prefix.size(1))
        targets = build_targets(text_ids, text_mask, image_prefix.size(1))
        if inputs_embeds.size(1) > model.config.sequence_len:
            raise ValueError(
                f"Sequence length {inputs_embeds.size(1)} exceeds model limit "
                f"{model.config.sequence_len}; reduce max_text_len or image size"
            )
        loss = model(inputs_embeds=inputs_embeds, idx=model_ids, targets=targets)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), grad_clip)
    optimizer.step()

    loss_value = loss.item()
    if not torch.isfinite(loss).item():
        raise FloatingPointError(f"Non-finite loss at step {step}")
    smooth_loss = ema_beta * smooth_loss + (1 - ema_beta) * loss_value
    debiased_loss = smooth_loss / (1 - ema_beta ** (step + 1))

    if master_process and (step % log_every == 0 or step == num_iterations - 1):
        print0(f"step {step:05d}/{num_iterations:05d} | loss: {debiased_loss:.6f}")
        wandb_run.log({"step": step, "train/loss": debiased_loss})

    if save_every > 0 and step > 0 and step % save_every == 0 and master_process:
        os.makedirs(output_dir, exist_ok=True)
        torch.save(
            {
                "adapter": adapter.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": user_config,
            },
            os.path.join(output_dir, f"adapter_{step:06d}.pt"),
        )

# -----------------------------------------------------------------------------
# Save adapter
if master_process:
    os.makedirs(output_dir, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, f"adapter_{num_iterations:06d}.pt")
    torch.save(
        {
            "adapter": adapter.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": num_iterations,
            "config": user_config,
        },
        checkpoint_path,
    )
    metadata = {
        "step": num_iterations,
        "checkpoint_dir": checkpoint_dir,
        "model_tag": model_tag,
        "tokenizer_dir": tokenizer_dir,
        "model_config": model.config.__dict__,
        "vision_config": {
            "type": vision_model,
            "model_name": vision_model_name or None,
            "vision_dim": vision_dim,
            "patch_size": patch_size,
            "image_size": image_size,
            "num_patches": vision_encoder.num_patches,
        },
        "dataset": {
            "name": dataset,
            "split": dataset_split if dataset != "synthetic" else None,
        },
        "projector": {
            "image_prefix_len": vision_encoder.num_patches + 2,
            "max_text_len": max_text_len,
        },
        "user_config": user_config,
    }
    with open(os.path.join(output_dir, f"meta_{num_iterations:06d}.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print0(f"Saved adapter to {checkpoint_path}")

wandb_run.finish()
compute_cleanup()
