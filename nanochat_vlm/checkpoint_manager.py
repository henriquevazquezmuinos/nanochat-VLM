"""
Utilities for saving and loading model/optim/state checkpoints.
"""
import os
import re
import json
import logging
import torch

from nanochat_vlm.common import get_base_dir
from nanochat_vlm.gpt import GPT, GPTConfig
from nanochat_vlm.tokenizer import get_tokenizer
from nanochat_vlm.common import setup_default_logging

# Set up logging
setup_default_logging()
logger = logging.getLogger(__name__)
def log0(message):
    if int(os.environ.get('RANK', 0)) == 0:
        logger.info(message)

def strip_compile_prefix(state_dict):
    """Remove the _orig_mod. prefix added by torch.compile."""
    return {key.removeprefix("_orig_mod."): value for key, value in state_dict.items()}


def _patch_missing_config_keys(model_config_kwargs):
    """Add default values for new config keys missing in old checkpoints."""
    # Old models were trained with full context (no sliding window)
    if "window_pattern" not in model_config_kwargs:
        model_config_kwargs["window_pattern"] = "L"
        log0(f"Patching missing window_pattern in model config to 'L'")

def _patch_missing_keys(model_data, model_config):
    """Add default values for new parameters that may be missing in old checkpoints."""
    from nanochat_vlm.gpt import has_ve

    n_layer = model_config.n_layer
    # resid_lambdas defaults to 1.0 (identity scaling)
    if "resid_lambdas" not in model_data:
        model_data["resid_lambdas"] = torch.ones(n_layer)
        log0(f"Patching missing resid_lambdas in model data to 1.0")
    # x0_lambdas defaults to 0.0 (disabled)
    if "x0_lambdas" not in model_data:
        model_data["x0_lambdas"] = torch.zeros(n_layer)
        log0(f"Patching missing x0_lambdas in model data to 0.0")
    # The remaining components were added after the original nanochat GPT.
    # Disable them when loading a checkpoint that predates them.
    if "smear_gate.weight" not in model_data:
        model_data["smear_gate.weight"] = torch.zeros(1, 24)
        log0("Patching missing smear_gate.weight in model data to 0.0")
    if "smear_lambda" not in model_data:
        model_data["smear_lambda"] = torch.zeros(1)
        log0("Patching missing smear_lambda in model data to 0.0")
    if "backout_lambda" not in model_data:
        model_data["backout_lambda"] = torch.zeros(1)
        log0("Patching missing backout_lambda in model data to 0.0")

    padded_vocab_size = model_data["transformer.wte.weight"].shape[0]
    head_dim = model_config.n_embd // model_config.n_head
    kv_dim = model_config.n_kv_head * head_dim
    for layer_idx in range(n_layer):
        if not has_ve(layer_idx, n_layer):
            continue
        ve_key = f"value_embeds.{layer_idx}.weight"
        if ve_key not in model_data:
            model_data[ve_key] = torch.zeros(padded_vocab_size, kv_dim)
            log0(f"Patching missing {ve_key} in model data to 0.0")
        gate_key = f"transformer.h.{layer_idx}.attn.ve_gate.weight"
        if gate_key not in model_data:
            model_data[gate_key] = torch.zeros(model_config.n_kv_head, 12)
            log0(f"Patching missing {gate_key} in model data to 0.0")


def _pad_vocab_weights(model_data, model):
    """Pad vocab-sized checkpoint tensors to the model's padded vocab size.

    GPT pads embedding/unembedding rows up to a multiple of 64 for efficiency.
    Older checkpoints (including ones produced by earlier vocabulary expansion)
    may only store the tokenizer's vocab rows, so pad them with zeros before
    loading. The extra rows are never read: token ids stay below the tokenizer
    vocab size and forward() slices the logits back to config.vocab_size.
    """
    target_rows = model.transformer.wte.weight.shape[0]
    vocab_keys = ["transformer.wte.weight", "lm_head.weight"]
    vocab_keys.extend(
        key
        for key in model_data
        if key.startswith("value_embeds.") and key.endswith(".weight")
    )
    for key in vocab_keys:
        if key not in model_data:
            continue
        weight = model_data[key]
        if weight.shape[0] == target_rows:
            continue
        if weight.shape[0] > target_rows:
            model_data[key] = weight[:target_rows].clone()
        else:
            padded = weight.new_zeros((target_rows, *weight.shape[1:]))
            padded[: weight.shape[0]].copy_(weight)
            model_data[key] = padded
        log0(f"Padding {key} rows from {weight.shape[0]} to {target_rows}")


def infer_model_config(model_data, sequence_len=2048, vocab_size=None):
    """Infer a GPTConfig from raw weights when metadata is unavailable."""
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    if "transformer.wte.weight" not in model_data:
        raise KeyError("state_dict has no transformer.wte.weight; cannot infer model config")
    rows, n_embd = model_data["transformer.wte.weight"].shape
    if vocab_size is None:
        vocab_size = rows
    layer_indices = []
    for key in model_data:
        match = re.match(r"transformer\.h\.(\d+)\.", key)
        if match:
            layer_indices.append(int(match.group(1)))
    if not layer_indices:
        raise KeyError("state_dict has no transformer.h.* weights; cannot infer model depth")
    n_layer = max(layer_indices) + 1
    n_head = max(1, (n_embd + 127) // 128)
    has_new_params = any(
        key in model_data
        for key in ("resid_lambdas", "x0_lambdas", "smear_gate.weight", "smear_lambda", "backout_lambda")
    ) or any(key.startswith("value_embeds.") for key in model_data)
    return GPTConfig(
        sequence_len=sequence_len,
        vocab_size=int(vocab_size),
        n_layer=n_layer,
        n_head=n_head,
        n_kv_head=n_head,
        n_embd=int(n_embd),
        window_pattern="SSSL" if has_new_params else "L",
    )

def save_checkpoint(checkpoint_dir, step, model_data, optimizer_data, meta_data, rank=0):
    if rank == 0:
        os.makedirs(checkpoint_dir, exist_ok=True)
        # Save the model state parameters
        model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
        torch.save(model_data, model_path)
        logger.info(f"Saved model parameters to: {model_path}")
        # Save the metadata dict as json
        meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_data, f, indent=2)
        logger.info(f"Saved metadata to: {meta_path}")
    # Note that optimizer state is sharded across ranks, so each rank must save its own.
    if optimizer_data is not None:
        os.makedirs(checkpoint_dir, exist_ok=True)
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        torch.save(optimizer_data, optimizer_path)
        logger.info(f"Saved optimizer state to: {optimizer_path}")

def load_checkpoint(checkpoint_dir, step, device, load_optimizer=False, rank=0):
    # Load the model state
    model_path = os.path.join(checkpoint_dir, f"model_{step:06d}.pt")
    try:
        model_data = torch.load(model_path, map_location=device)
    except RuntimeError as exc:
        size = os.path.getsize(model_path) if os.path.exists(model_path) else 0
        raise RuntimeError(
            f"Failed to load checkpoint {model_path} ({size} bytes). "
            "The file is likely truncated or corrupted; re-download or re-save it."
        ) from exc
    # Load the optimizer state if requested
    optimizer_data = None
    if load_optimizer:
        optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
        optimizer_data = torch.load(optimizer_path, map_location=device)
    # Load the metadata (may be absent for checkpoints saved without it)
    meta_path = os.path.join(checkpoint_dir, f"meta_{step:06d}.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta_data = json.load(f)
    else:
        meta_data = None
    return model_data, optimizer_data, meta_data


def build_model(checkpoint_dir, step, device, phase, tokenizer_dir=None, sequence_len=None, config_overrides=None):
    """
    A bunch of repetitive code to build a model from a given checkpoint.
    Returns:
    - base model - uncompiled, not wrapped in DDP
    - tokenizer
    - meta data saved during base model training
    """
    assert phase in ["train", "eval"], f"Invalid phase: {phase}"
    device = device if isinstance(device, torch.device) else torch.device(device)
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, step, device, load_optimizer=False)
    if device.type in {"cpu", "mps"}:
        # Convert bfloat16 tensors to float for CPU inference
        model_data = {
            k: v.float() if v.dtype == torch.bfloat16 else v
            for k, v in model_data.items()
        }
    # Hack: fix torch compile issue, which prepends all keys with _orig_mod.
    model_data = {k.removeprefix("_orig_mod."): v for k, v in model_data.items()}
    if tokenizer_dir is None and meta_data is not None:
        tokenizer_dir = meta_data.get("tokenizer_dir")
    tokenizer = get_tokenizer(tokenizer_dir)
    if meta_data is not None and "model_config" in meta_data:
        model_config_kwargs = dict(meta_data["model_config"])
    else:
        inferred = infer_model_config(
            model_data,
            sequence_len=sequence_len or 2048,
            vocab_size=tokenizer.get_vocab_size(),
        )
        model_config_kwargs = dict(inferred.__dict__)
        log0(f"No metadata model_config found in {checkpoint_dir}; inferred {model_config_kwargs}")
        if meta_data is None:
            meta_data = {"step": step, "model_config": model_config_kwargs, "inferred_config": True}
        else:
            meta_data["model_config"] = model_config_kwargs
            meta_data["inferred_config"] = True
    if sequence_len:
        model_config_kwargs["sequence_len"] = sequence_len
    if config_overrides:
        model_config_kwargs.update(config_overrides)
    _patch_missing_config_keys(model_config_kwargs)
    log0(f"Building model with config: {model_config_kwargs}")
    model_config = GPTConfig(**model_config_kwargs)
    _patch_missing_keys(model_data, model_config)
    with torch.device("meta"):
        model = GPT(model_config)
    # Load the model state
    model.to_empty(device=device)
    model.init_weights() # note: this is dumb, but we need to init the rotary embeddings. TODO: fix model re-init
    _pad_vocab_weights(model_data, model)
    model.load_state_dict(model_data, strict=True, assign=True)
    # Put the model in the right training phase / mode
    if phase == "eval":
        model.eval()
    else:
        model.train()
    # Sanity check: compatibility between model and tokenizer
    assert tokenizer.get_vocab_size() == model_config_kwargs["vocab_size"], f"Tokenizer vocab size {tokenizer.get_vocab_size()} does not match model config vocab size {model_config_kwargs['vocab_size']}"
    return model, tokenizer, meta_data


def find_largest_model(checkpoints_dir):
    # attempt to guess the model tag: take the biggest model available
    model_tags = [f for f in os.listdir(checkpoints_dir) if os.path.isdir(os.path.join(checkpoints_dir, f))]
    if not model_tags:
        raise FileNotFoundError(f"No checkpoints found in {checkpoints_dir}")
    # 1) normally all model tags are of the form d<number>, try that first:
    candidates = []
    for model_tag in model_tags:
        match = re.match(r"d(\d+)", model_tag)
        if match:
            model_depth = int(match.group(1))
            candidates.append((model_depth, model_tag))
    if candidates:
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1]
    # 2) if that failed, take the most recently updated model:
    model_tags.sort(key=lambda x: os.path.getmtime(os.path.join(checkpoints_dir, x)), reverse=True)
    return model_tags[0]


def find_last_step(checkpoint_dir):
    # Look into checkpoint_dir and find model_<step>.pt with the highest step
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if re.search(r'model_(\d+)\.pt$', f)]
    if not checkpoint_files:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
    last_step = max(int(f.split("_")[-1].split(".")[0]) for f in checkpoint_files)
    return last_step

# -----------------------------------------------------------------------------
# convenience functions that take into account nanochat's directory structure

def load_model_from_dir(checkpoints_dir, device, phase, model_tag=None, step=None, tokenizer_dir=None,
                        sequence_len=None, config_overrides=None):
    if model_tag is None:
        # guess the model tag by defaulting to the largest model
        model_tag = find_largest_model(checkpoints_dir)
        log0(f"No model tag provided, guessing model tag: {model_tag}")
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        # guess the step by defaulting to the last step
        step = find_last_step(checkpoint_dir)
    assert step is not None, f"No checkpoints found in {checkpoint_dir}"
    # build the model
    log0(f"Loading model from {checkpoint_dir} with step {step}")
    model, tokenizer, meta_data = build_model(
        checkpoint_dir,
        step,
        device,
        phase,
        tokenizer_dir=tokenizer_dir,
        sequence_len=sequence_len,
        config_overrides=config_overrides,
    )
    return model, tokenizer, meta_data

def load_model(source, *args, **kwargs):
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    return load_model_from_dir(checkpoints_dir, *args, **kwargs)

def load_optimizer_state(source, device, rank, model_tag=None, step=None):
    """Load just the optimizer shard for a given rank, without re-loading the model."""
    model_dir = {
        "base": "base_checkpoints",
        "sft": "chatsft_checkpoints",
        "rl": "chatrl_checkpoints",
    }[source]
    base_dir = get_base_dir()
    checkpoints_dir = os.path.join(base_dir, model_dir)
    if model_tag is None:
        model_tag = find_largest_model(checkpoints_dir)
    checkpoint_dir = os.path.join(checkpoints_dir, model_tag)
    if step is None:
        step = find_last_step(checkpoint_dir)
    optimizer_path = os.path.join(checkpoint_dir, f"optim_{step:06d}_rank{rank:d}.pt")
    if not os.path.exists(optimizer_path):
        log0(f"Optimizer checkpoint not found: {optimizer_path}")
        return None
    log0(f"Loading optimizer state from {optimizer_path}")
    optimizer_data = torch.load(optimizer_path, map_location=device)
    return optimizer_data
