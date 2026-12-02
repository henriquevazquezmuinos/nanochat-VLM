"""Shared VLM inference helpers used by generation and evaluation."""

import json
import os
from dataclasses import dataclass

import torch

from nanochat_vlm.checkpoint_manager import load_model_from_dir
from nanochat_vlm.engine import Engine
from nanochat_vlm.projector import ImagePrefixAdapter
from nanochat_vlm.tokenizer_vlm import get_vision_token_ids
from nanochat_vlm.vlm_data import render_generation_prompt
from nanochat_vlm.vision import build_vision_encoder, freeze_module


@dataclass
class Pipeline:
    model: object
    tokenizer: object
    vision_encoder: object
    adapter: object
    device: object
    vision_config: dict
    model_meta: dict


def model_dtype(model):
    return model.transformer.wte.weight.dtype


def load_adapter_checkpoint(path, device):
    payload = torch.load(path, map_location=device)
    if isinstance(payload, dict) and "adapter" in payload:
        return payload["adapter"], payload
    return payload, {}


def load_adapter_metadata(adapter_path, payload):
    meta = payload.get("metadata") if isinstance(payload, dict) else None
    if isinstance(meta, dict):
        return meta
    directory = os.path.dirname(os.path.abspath(adapter_path))
    base = os.path.basename(adapter_path)
    if base.startswith("adapter_") and base.endswith(".pt"):
        meta_path = os.path.join(directory, "meta_" + base[len("adapter_"):-3] + ".json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                return json.load(f)
    return {}


def resolve_vision_config(adapter_meta, adapter_state, args):
    vision = adapter_meta.get("vision_config", {}) if adapter_meta else {}
    projector_weight = adapter_state.get("projector.proj.weight")
    if projector_weight is None:
        raise KeyError("Adapter state has no projector.proj.weight")
    vision_dim = vision.get("vision_dim") or args.vision_dim or projector_weight.shape[1]
    if projector_weight.shape[1] != vision_dim:
        raise ValueError(
            f"Adapter expects vision_dim {projector_weight.shape[1]}, got {vision_dim}"
        )
    return {
        "name": args.vision_model or vision.get("type", "dummy"),
        "model_name": args.vision_model_name or vision.get("model_name"),
        "image_size": vision.get("image_size", args.image_size),
        "vision_dim": vision_dim,
        "patch_size": vision.get("patch_size", args.patch_size),
        "num_patches": vision.get("num_patches"),
    }


def load_pipeline(
    checkpoint_dir,
    device,
    model_tag="",
    step=-1,
    tokenizer_dir="",
    sequence_len=0,
    adapter_path=None,
    vision_model="",
    vision_model_name="",
    vision_dim=0,
    patch_size=16,
    image_size=224,
    n_head=0,
    n_kv_head=0,
    print_fn=print,
):
    if not adapter_path:
        raise ValueError("adapter_path is required")
    model, tokenizer, model_meta = load_model_from_dir(
        checkpoint_dir,
        device,
        phase="eval",
        model_tag=model_tag or None,
        step=None if step < 0 else step,
        tokenizer_dir=tokenizer_dir or None,
        sequence_len=sequence_len or None,
        config_overrides={
            key: value
            for key, value in (("n_head", n_head), ("n_kv_head", n_kv_head))
            if value
        } or None,
    )
    for param in model.parameters():
        param.requires_grad_(False)

    adapter_state, payload = load_adapter_checkpoint(adapter_path, device)
    adapter_meta = load_adapter_metadata(adapter_path, payload)
    vision_config = resolve_vision_config(
        adapter_meta,
        adapter_state,
        type("VisionArgs", (), {
            "vision_model": vision_model,
            "vision_model_name": vision_model_name,
            "vision_dim": vision_dim,
            "patch_size": patch_size,
            "image_size": image_size,
        })(),
    )

    vision_encoder = build_vision_encoder(
        vision_config["name"],
        vision_dim=vision_config["vision_dim"],
        patch_size=vision_config["patch_size"],
        image_size=vision_config["image_size"],
        model_name=vision_config["model_name"],
    ).to(device)
    freeze_module(vision_encoder)

    adapter = ImagePrefixAdapter(vision_config["vision_dim"], model.config.n_embd).to(device)
    adapter.load_state_dict(adapter_state, strict=True)
    adapter.eval()

    if vision_config["num_patches"] is not None and vision_config["num_patches"] != vision_encoder.num_patches:
        raise ValueError(
            f"Adapter was trained with {vision_config['num_patches']} patches but the encoder "
            f"produces {vision_encoder.num_patches}"
        )
    print_fn(
        f"Loaded model: vocab {model.config.vocab_size:,}, sequence {model.config.sequence_len}"
    )
    print_fn(
        f"Vision encoder: {vision_config['name']} "
        f"({vision_encoder.num_patches} patches, dim {vision_encoder.vision_dim})"
    )
    return Pipeline(
        model=model,
        tokenizer=tokenizer,
        vision_encoder=vision_encoder,
        adapter=adapter,
        device=device,
        vision_config=vision_config,
        model_meta=model_meta,
    )


@torch.inference_mode()
def build_image_prefix(vision_encoder, adapter, image, device=None, dtype=None):
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if device is None:
        device = next(adapter.parameters()).device
    image = image.to(device=device, dtype=torch.float32)
    features = vision_encoder(image)
    prefix = adapter(features)
    if dtype is not None:
        prefix = prefix.to(dtype=dtype)
    return prefix


@torch.inference_mode()
def generate_caption_with_prefix(
    model,
    tokenizer,
    image_prefix,
    prompt="Describe the image.",
    max_tokens=32,
    temperature=0.0,
    top_k=None,
    seed=42,
    use_chat=True,
):
    device = model.get_device()
    dtype = model_dtype(model)
    image_prefix = image_prefix.to(device=device, dtype=dtype)
    try:
        image_token_id = tokenizer.encode_special("<|image|>")
    except Exception:
        image_token_id = tokenizer.get_bos_token_id()
    if image_token_id is None:
        image_token_id = tokenizer.get_bos_token_id()
    prefix_token_ids = torch.full(
        (1, image_prefix.size(1)),
        image_token_id,
        dtype=torch.long,
        device=device,
    )
    if use_chat:
        prompt_ids = render_generation_prompt(tokenizer, prompt)
    else:
        prompt_ids = tokenizer.encode(prompt, prepend=tokenizer.get_bos_token_id())
    engine = Engine(model, tokenizer)
    results, _ = engine.generate_batch(
        prompt_ids,
        num_samples=1,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        prefix_embeds=image_prefix,
        prefix_token_ids=prefix_token_ids,
        banned_token_ids=get_vision_token_ids(tokenizer),
    )
    generated = results[0][len(prompt_ids):]
    return tokenizer.decode(generated), generated


@torch.inference_mode()
def generate_caption(
    model,
    tokenizer,
    vision_encoder,
    adapter,
    image,
    prompt="Describe the image.",
    max_tokens=32,
    temperature=0.0,
    top_k=None,
    seed=42,
    use_chat=True,
):
    image_prefix = build_image_prefix(
        vision_encoder,
        adapter,
        image,
        device=model.get_device(),
        dtype=model_dtype(model),
    )
    return generate_caption_with_prefix(
        model,
        tokenizer,
        image_prefix,
        prompt=prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        use_chat=use_chat,
    )
