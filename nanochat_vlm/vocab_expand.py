"""Append-only vocabulary expansion for nanochat checkpoints."""

import json
import os

import torch
import tiktoken

from nanochat_vlm.checkpoint_manager import (
    infer_model_config,
    load_checkpoint,
    save_checkpoint,
    strip_compile_prefix,
)
from nanochat_vlm.tokenizer import RustBPETokenizer
from nanochat_vlm.tokenizer_vlm import VISION_SPECIAL_TOKENS


def _encoding_fields(enc):
    pat_str = getattr(enc, "_pat_str", None)
    mergeable_ranks = getattr(enc, "_mergeable_ranks", None)
    special_tokens = getattr(enc, "_special_tokens", None)
    if pat_str is None or mergeable_ranks is None or special_tokens is None:
        raise RuntimeError(
            "This tiktoken version does not expose the encoding internals needed "
            "for append-only expansion (_pat_str, _mergeable_ranks, _special_tokens)."
        )
    return pat_str, dict(mergeable_ranks), dict(special_tokens)


def _compute_token_bytes(tokenizer):
    vocab_size = tokenizer.get_vocab_size()
    special_set = set(tokenizer.get_special_tokens())
    values = []
    for token_id in range(vocab_size):
        token_str = tokenizer.decode([token_id])
        values.append(0 if token_str in special_set else len(token_str.encode("utf-8")))
    return torch.tensor(values, dtype=torch.int32)


def expand_tokenizer(old_dir, new_dir, new_special_tokens=None):
    new_special_tokens = list(new_special_tokens or VISION_SPECIAL_TOKENS)
    if os.path.abspath(old_dir) == os.path.abspath(new_dir):
        raise ValueError("Refusing to overwrite the original tokenizer directory")

    old_tokenizer = RustBPETokenizer.from_directory(old_dir)
    enc = old_tokenizer.enc
    pat_str, mergeable_ranks, old_specials = _encoding_fields(enc)
    old_vocab_size = enc.n_vocab

    next_id = max(old_vocab_size, max(old_specials.values(), default=-1) + 1)
    new_specials = dict(old_specials)
    added_special_tokens = {}
    for name in new_special_tokens:
        if name in new_specials:
            added_special_tokens[name] = new_specials[name]
            continue
        new_specials[name] = next_id
        added_special_tokens[name] = next_id
        next_id += 1

    new_enc = tiktoken.Encoding(
        name=f"{enc.name}-vlm",
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=new_specials,
    )
    new_tokenizer = RustBPETokenizer(new_enc, "<|bos|>")
    new_tokenizer.save(new_dir)

    token_bytes_path = os.path.join(old_dir, "token_bytes.pt")
    if os.path.exists(token_bytes_path):
        old_token_bytes = torch.load(token_bytes_path, map_location="cpu")
    else:
        old_token_bytes = _compute_token_bytes(old_tokenizer)

    new_vocab_size = new_enc.n_vocab
    new_token_bytes = torch.zeros(new_vocab_size, dtype=torch.int32)
    copy_rows = min(old_token_bytes.numel(), new_vocab_size)
    if copy_rows > 0:
        new_token_bytes[:copy_rows] = old_token_bytes[:copy_rows].to(torch.int32)
    for token_id in added_special_tokens.values():
        if 0 <= token_id < new_vocab_size:
            new_token_bytes[token_id] = 0
    torch.save(new_token_bytes, os.path.join(new_dir, "token_bytes.pt"))

    info = {
        "old_vocab_size": old_vocab_size,
        "new_vocab_size": new_vocab_size,
        "added_special_tokens": added_special_tokens,
        "new_special_tokens": new_special_tokens,
        "tokenizer_dir": os.path.abspath(new_dir),
    }
    with open(os.path.join(new_dir, "vlm_vocab_expansion.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


def expand_checkpoint(
    checkpoint_dir,
    step,
    out_checkpoint_dir,
    new_vocab_size,
    tokenizer_dir=None,
    old_tokenizer_vocab_size=None,
    new_special_tokens=None,
    new_wte_std=1.0,
    sequence_len=None,
):
    if os.path.abspath(checkpoint_dir) == os.path.abspath(out_checkpoint_dir):
        raise ValueError("Refusing to overwrite the original checkpoint directory")

    model_data, _, meta_data = load_checkpoint(checkpoint_dir, step, "cpu", load_optimizer=False)
    model_data = strip_compile_prefix(model_data)

    if meta_data is None or "model_config" not in meta_data:
        inferred = infer_model_config(
            model_data,
            sequence_len=sequence_len or 2048,
            vocab_size=old_tokenizer_vocab_size,
        )
        inferred_kwargs = dict(inferred.__dict__)
        if meta_data is None:
            meta_data = {"step": step, "user_config": {}, "inferred_config": True}
        meta_data["model_config"] = inferred_kwargs
    old_model_vocab_size = meta_data["model_config"]["vocab_size"]
    if old_tokenizer_vocab_size is None:
        old_tokenizer_vocab_size = old_model_vocab_size
    if old_tokenizer_vocab_size > old_model_vocab_size:
        raise ValueError(
            f"Tokenizer vocab ({old_tokenizer_vocab_size}) is larger than model vocab "
            f"({old_model_vocab_size})"
        )
    if new_vocab_size < old_tokenizer_vocab_size:
        raise ValueError(
            f"New vocab ({new_vocab_size}) is smaller than old tokenizer vocab "
            f"({old_tokenizer_vocab_size})"
        )

    vocab_keys = ["transformer.wte.weight", "lm_head.weight"]
    vocab_keys.extend(
        key
        for key in model_data
        if key.startswith("value_embeds.") and key.endswith(".weight")
    )
    old_rows = model_data["transformer.wte.weight"].shape[0]
    if old_rows != old_model_vocab_size:
        # Newer nanochat checkpoints pad the embedding rows to a multiple of 64.
        new_rows = ((new_vocab_size + 63) // 64) * 64
    else:
        new_rows = new_vocab_size
    for key in vocab_keys:
        weight = model_data[key]
        if weight.shape[0] != old_rows:
            raise ValueError(
                f"{key} has {weight.shape[0]} rows, expected {old_rows}"
            )
        new_weight = weight.new_empty((new_rows, weight.shape[1]))
        if key.startswith("transformer") or key.startswith("value_embeds."):
            torch.nn.init.normal_(new_weight, mean=0.0, std=new_wte_std)
        else:
            new_weight.zero_()
        copy_rows = min(old_rows, new_rows)
        if copy_rows > 0:
            new_weight[:copy_rows].copy_(weight[:copy_rows])
        model_data[key] = new_weight

    meta_data["model_config"]["vocab_size"] = new_vocab_size
    if tokenizer_dir is not None:
        meta_data["tokenizer_dir"] = os.path.abspath(tokenizer_dir)
    meta_data["vocab_expansion"] = {
        "old_model_vocab_size": old_model_vocab_size,
        "old_tokenizer_vocab_size": old_tokenizer_vocab_size,
        "new_vocab_size": new_vocab_size,
        "new_special_tokens": list(new_special_tokens or VISION_SPECIAL_TOKENS),
        "source_checkpoint_dir": os.path.abspath(checkpoint_dir),
        "source_step": step,
    }

    save_checkpoint(out_checkpoint_dir, step, model_data, None, meta_data)
    return meta_data
