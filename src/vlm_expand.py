"""Expand a nanochat tokenizer and checkpoint with new vision special tokens."""

import argparse
import glob
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.checkpoint_manager import find_largest_model, find_last_step
from nanochat_vlm.common import get_base_dir
from nanochat_vlm.tokenizer_vlm import VISION_SPECIAL_TOKENS
from nanochat_vlm.vocab_expand import expand_checkpoint, expand_tokenizer


def parse_specials(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def has_checkpoint_files(path):
    return bool(glob.glob(os.path.join(path, "model_*.pt")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer-dir",
        default=os.path.join(get_base_dir(), "tokenizer"),
        help="Existing tokenizer directory",
    )
    parser.add_argument(
        "--out-tokenizer-dir",
        default=os.path.join(get_base_dir(), "tokenizer_vlm"),
        help="Directory for the expanded tokenizer",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="",
        help="Checkpoint directory, or a checkpoints root containing model tags",
    )
    parser.add_argument(
        "--out-checkpoint-dir",
        default="",
        help="Output checkpoint directory (default: <checkpoint-dir>_vlm)",
    )
    parser.add_argument(
        "--model-tag",
        default="",
        help="Optional model tag below --checkpoint-dir (e.g. d20)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=-1,
        help="Checkpoint step (-1 means latest)",
    )
    parser.add_argument(
        "--new-specials",
        default=",".join(VISION_SPECIAL_TOKENS),
        help="Comma-separated special tokens to append",
    )
    parser.add_argument(
        "--new-wte-std",
        type=float,
        default=1.0,
        help="Std for newly initialized wte rows",
    )
    args = parser.parse_args()

    new_special_tokens = parse_specials(args.new_specials)
    tokenizer_info = expand_tokenizer(
        args.tokenizer_dir,
        args.out_tokenizer_dir,
        new_special_tokens=new_special_tokens,
    )
    print(json.dumps(tokenizer_info, indent=2))

    if not args.checkpoint_dir:
        return

    checkpoint_dir = args.checkpoint_dir
    if args.model_tag:
        checkpoint_dir = os.path.join(checkpoint_dir, args.model_tag)
    if not has_checkpoint_files(checkpoint_dir):
        checkpoint_dir = os.path.join(checkpoint_dir, find_largest_model(checkpoint_dir))

    step = find_last_step(checkpoint_dir) if args.step < 0 else args.step
    out_checkpoint_dir = args.out_checkpoint_dir or f"{checkpoint_dir.rstrip(os.sep)}_vlm"

    meta_data = expand_checkpoint(
        checkpoint_dir,
        step,
        out_checkpoint_dir,
        new_vocab_size=tokenizer_info["new_vocab_size"],
        tokenizer_dir=args.out_tokenizer_dir,
        old_tokenizer_vocab_size=tokenizer_info["old_vocab_size"],
        new_special_tokens=new_special_tokens,
        new_wte_std=args.new_wte_std,
    )
    print(json.dumps(meta_data["vocab_expansion"], indent=2))
    print(f"Saved expanded checkpoint to {out_checkpoint_dir}")


if __name__ == "__main__":
    main()
