"""Generate captions from real images with a trained image-prefix adapter.

Examples:
    # one COCO test image
    python -m src.vlm_generate \
        --checkpoint-dir ~/.cache/nanochat/base_checkpoints --model-tag d20_vlm \
        --tokenizer-dir ~/.cache/nanochat/tokenizer_vlm \
        --adapter ~/.cache/nanochat/vlm_checkpoints/d20_vlm_projector/adapter_000020.pt \
        --vision-model clip --dataset coco --split test --index 0

    # one local image
    python -m src.vlm_generate ... --image path/to/photo.jpg

    # evaluate the first 50 COCO test images
    python -m src.vlm_generate ... --dataset coco --split test --limit 50
"""

import argparse
import os
import sys

from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.common import autodetect_device_type, compute_cleanup, compute_init, print0
from nanochat_vlm.vlm_datasets import iter_caption_rows, load_caption_example
from nanochat_vlm.vlm_inference import (
    generate_caption,
    load_adapter_checkpoint,
    load_adapter_metadata,
    load_pipeline,
    resolve_vision_config,
)
from nanochat_vlm.vlm_metrics import corpus_bleu4, exact_match
from nanochat_vlm.vision import preprocess_image


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", required=True, help="Checkpoint root containing model tags")
    parser.add_argument("--model-tag", default="", help="Model tag such as d20_vlm")
    parser.add_argument("--step", type=int, default=-1, help="Checkpoint step (-1 = latest)")
    parser.add_argument("--tokenizer-dir", default="", help="Expanded tokenizer directory")
    parser.add_argument("--sequence-len", type=int, default=0, help="Override when metadata is missing")
    parser.add_argument("--n-head", type=int, default=0, help="Override inferred attention head count")
    parser.add_argument("--n-kv-head", type=int, default=0, help="Override inferred KV head count")
    parser.add_argument("--adapter", required=True, help="Path to adapter_*.pt")
    parser.add_argument("--vision-model", default="", choices=["", "dummy", "clip"])
    parser.add_argument("--vision-model-name", default="", help="HF model name for CLIP")
    parser.add_argument("--vision-dim", type=int, default=0)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Path to a local image")
    source.add_argument("--dataset", choices=["coco", "flickr30k"], help="Real caption dataset")

    parser.add_argument("--split", default="test")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="Evaluate this many examples instead of one")
    parser.add_argument("--max-items", type=int, default=0, help="Cap the streamed dataset size")

    parser.add_argument("--prompt", default="Describe the image.")
    parser.add_argument("--raw-prompt", action="store_true", help="Do not wrap the prompt in chat tokens")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device-type", default="")
    return parser.parse_args(argv)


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

    top_k = args.top_k or None
    kwargs = dict(
        prompt=args.prompt,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=top_k,
        seed=args.seed,
        use_chat=not args.raw_prompt,
    )

    if args.image:
        with Image.open(args.image) as image:
            tensor = preprocess_image(image.convert("RGB"), pipeline.vision_config["image_size"])
        caption, tokens = generate_caption(
            pipeline.model,
            pipeline.tokenizer,
            pipeline.vision_encoder,
            pipeline.adapter,
            tensor,
            **kwargs,
        )
        print0(f"Image: {args.image}")
        print0(f"Caption: {caption}")
        print0(f"Tokens: {tokens}")
        compute_cleanup()
        return

    if args.limit > 0:
        rows = iter_caption_rows(args.dataset, args.split, max_items=args.max_items or 0)
        predictions = []
        references = []
        for index, row in enumerate(rows):
            if index >= args.limit:
                break
            tensor = preprocess_image(row["image"], pipeline.vision_config["image_size"])
            caption, _ = generate_caption(
                pipeline.model,
                pipeline.tokenizer,
                pipeline.vision_encoder,
                pipeline.adapter,
                tensor,
                **kwargs,
            )
            predictions.append(caption)
            references.append(row["captions"])
            print0(f"[{index}] {row['image_id']}")
            print0(f"  prediction: {caption}")
            print0(f"  reference:  {row['captions'][0]}")
        bleu = corpus_bleu4(predictions, references)
        exact = exact_match(predictions, references)
        print0(f"Evaluated {len(predictions)} examples")
        print0(f"BLEU-4: {bleu:.4f} | exact match: {exact:.4f}")
        compute_cleanup()
        return

    example = load_caption_example(
        args.dataset,
        args.split,
        index=args.index,
        image_size=pipeline.vision_config["image_size"],
        prompt=args.prompt,
    )
    caption, tokens = generate_caption(
        pipeline.model,
        pipeline.tokenizer,
        pipeline.vision_encoder,
        pipeline.adapter,
        example["image"],
        **kwargs,
    )
    print0(f"Dataset: {args.dataset}/{args.split} index {args.index} ({example['image_id']})")
    print0(f"Caption: {caption}")
    print0("References:")
    for reference in example["captions"]:
        print0(f"  - {reference}")
    print0(f"Tokens: {tokens}")
    compute_cleanup()


if __name__ == "__main__":
    main()
