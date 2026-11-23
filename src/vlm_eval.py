"""Evaluate a trained image-prefix adapter on held-out caption data.

Examples:
    python -m src.vlm_eval \
        --checkpoint-dir ~/.cache/nanochat/base_checkpoints --model-tag d20_vlm \
        --tokenizer-dir ~/.cache/nanochat/tokenizer_vlm \
        --adapter ~/.cache/nanochat/vlm_checkpoints/d20_vlm_projector/adapter_002000.pt \
        --vision-model clip \
        --task ablations --dataset coco --split test --limit 500

    python -m src.vlm_eval ... --task all --limit 200 --retrieval-limit 50
"""

import argparse
import datetime
import os
import subprocess
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.common import autodetect_device_type, compute_cleanup, compute_init, get_base_dir, print0
from nanochat_vlm.tokenizer import get_token_bytes
from nanochat_vlm.vlm_datasets import iter_eval_samples
from nanochat_vlm.vlm_eval import (
    EvalConfig,
    evaluate_ablations,
    evaluate_caption_loss,
    evaluate_captioning,
    evaluate_retrieval,
    result_to_markdown,
    write_result_json,
    write_result_markdown,
)
from nanochat_vlm.vlm_inference import load_pipeline


def git_commit():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def resolve_tokenizer_dir(tokenizer_dir, model_meta):
    if tokenizer_dir:
        return tokenizer_dir
    if model_meta.get("tokenizer_dir"):
        return model_meta["tokenizer_dir"]
    return os.path.join(get_base_dir(), "tokenizer")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--model-tag", default="")
    parser.add_argument("--step", type=int, default=-1)
    parser.add_argument("--tokenizer-dir", default="")
    parser.add_argument("--sequence-len", type=int, default=0)
    parser.add_argument("--n-head", type=int, default=0)
    parser.add_argument("--n-kv-head", type=int, default=0)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--vision-model", default="", choices=["", "dummy", "clip"])
    parser.add_argument("--vision-model-name", default="")
    parser.add_argument("--vision-dim", type=int, default=0)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)

    parser.add_argument(
        "--task",
        default="caption_loss",
        choices=["caption_loss", "ablations", "captioning", "retrieval", "all"],
    )
    parser.add_argument("--dataset", default="coco", choices=["coco", "flickr30k"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--retrieval-limit", type=int, default=50)
    parser.add_argument("--retrieval-candidates", type=int, default=1)
    parser.add_argument("--retrieval-random-control", action="store_true")

    parser.add_argument("--prompt", default="Describe the image.")
    parser.add_argument("--prompt-variants", default="", help="Pipe-separated prompts for caption-loss variants")
    parser.add_argument("--max-text-len", type=int, default=256)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--metrics", default="bleu4,cider")
    parser.add_argument("--corruptions", default="blank,noise,blur,crop,occlude,flip")
    parser.add_argument("--no-shuffled-captioning", action="store_true")

    parser.add_argument("--output", default="", help="JSON output path")
    parser.add_argument("--markdown", default="", help="Markdown output path")
    parser.add_argument("--device-type", default="")
    return parser.parse_args(argv)


def make_config(args, prompt=None):
    return EvalConfig(
        prompt=prompt if prompt is not None else args.prompt,
        max_text_len=args.max_text_len,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k or None,
        seed=args.seed,
        batch_size=args.batch_size,
        bootstrap_samples=args.bootstrap,
        metrics=tuple(m.strip() for m in args.metrics.split(",") if m.strip()),
        include_shuffled_captioning=not args.no_shuffled_captioning,
        corruptions=tuple(c.strip() for c in args.corruptions.split(",") if c.strip()),
        retrieval_candidates_per_image=args.retrieval_candidates,
        retrieval_include_random_adapter=args.retrieval_random_control,
    )


def main(argv=None):
    args = parse_args(argv)
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)

    pipeline = load_pipeline(
        checkpoint_dir=args.checkpoint_dir,
        device=device,
        model_tag=args.model_tag,
        step=args.step,
        tokenizer_dir=args.tokenizer_dir,
        sequence_len=args.sequence_len,
        adapter_path=args.adapter,
        vision_model=args.vision_model,
        vision_model_name=args.vision_model_name,
        vision_dim=args.vision_dim,
        patch_size=args.patch_size,
        image_size=args.image_size,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        print_fn=print0,
    )
    tokenizer_dir = resolve_tokenizer_dir(args.tokenizer_dir, pipeline.model_meta)
    token_bytes = get_token_bytes(device=device, tokenizer_dir=tokenizer_dir)
    print0(f"Token bytes: {tokenizer_dir}")

    image_size = pipeline.vision_config["image_size"]

    def samples(limit=None):
        return iter_eval_samples(
            args.dataset,
            args.split,
            image_size=image_size,
            max_items=args.limit if limit is None else limit,
            prompt=args.prompt,
        )

    config = make_config(args)
    task = args.task
    metrics = {}
    per_example = {}

    if task in ("caption_loss", "all"):
        print0(f"[caption_loss] {args.dataset}/{args.split} limit={args.limit}")
        result = evaluate_caption_loss(
            pipeline.model, pipeline.tokenizer, pipeline.vision_encoder, pipeline.adapter,
            samples(), token_bytes, config, device=device,
        )
        metrics["caption_loss"] = result["metrics"]
        per_example["caption_loss"] = result["per_example"]

        if args.prompt_variants:
            variants = [p.strip() for p in args.prompt_variants.split("|")]
            metrics["prompt_variants"] = {}
            for prompt in variants:
                print0(f"[caption_loss] prompt={prompt!r}")
                variant_result = evaluate_caption_loss(
                    pipeline.model, pipeline.tokenizer, pipeline.vision_encoder, pipeline.adapter,
                    samples(), token_bytes, make_config(args, prompt=prompt), device=device,
                )
                metrics["prompt_variants"][prompt] = variant_result["metrics"]

    if task in ("ablations", "all"):
        print0(f"[ablations] {args.dataset}/{args.split} limit={args.limit}")
        result = evaluate_ablations(
            pipeline.model, pipeline.tokenizer, pipeline.vision_encoder, pipeline.adapter,
            samples(), token_bytes, config, device=device,
        )
        metrics["ablations"] = result["metrics"]
        per_example["ablations"] = result["per_example"]

    if task in ("captioning", "all"):
        print0(f"[captioning] {args.dataset}/{args.split} limit={args.limit}")
        result = evaluate_captioning(
            pipeline.model, pipeline.tokenizer, pipeline.vision_encoder, pipeline.adapter,
            samples(), config, device=device,
        )
        metrics["captioning"] = result["metrics"]
        per_example["captioning"] = result["per_example"]

    if task in ("retrieval", "all"):
        retrieval_limit = args.retrieval_limit or args.limit
        if retrieval_limit <= 0:
            raise ValueError("Retrieval requires --retrieval-limit or --limit > 0")
        print0(f"[retrieval] {args.dataset}/{args.split} limit={retrieval_limit}")
        result = evaluate_retrieval(
            pipeline.model, pipeline.tokenizer, pipeline.vision_encoder, pipeline.adapter,
            samples(limit=retrieval_limit), config, device=device,
        )
        metrics["retrieval"] = result["metrics"]
        per_example["retrieval"] = result["per_example"]

    result = {
        "meta": {
            "git_commit": git_commit(),
            "checkpoint_dir": os.path.abspath(args.checkpoint_dir),
            "model_tag": args.model_tag,
            "step": args.step,
            "adapter": os.path.abspath(args.adapter),
            "tokenizer_dir": os.path.abspath(tokenizer_dir),
            "vision": pipeline.vision_config,
            "dataset": args.dataset,
            "split": args.split,
            "limit": args.limit,
            "task": task,
            "prompt": args.prompt,
            "decoding": {
                "temperature": args.temperature,
                "top_k": args.top_k or None,
                "max_new_tokens": args.max_new_tokens,
            },
            "seed": args.seed,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "metrics": metrics,
        "per_example": per_example,
    }

    output = args.output or os.path.join(
        "eval", f"{args.dataset}_{args.split}_{task}.json"
    )
    markdown = args.markdown or (
        os.path.splitext(output)[0] + ".md" if args.output else os.path.join(
            "eval", f"{args.dataset}_{args.split}_{task}.md"
        )
    )
    write_result_json(result, output)
    write_result_markdown(result, markdown)
    print0(f"Wrote {output} and {markdown}")
    print0(result_to_markdown(result))
    compute_cleanup()


if __name__ == "__main__":
    main()
