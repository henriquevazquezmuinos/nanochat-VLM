"""Evaluation loops for the continuous-prefix VLM adapter."""

import json
import math
import os
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from nanochat_vlm.projector import ImagePrefixAdapter
from nanochat_vlm.vlm_data import (
    build_model_ids,
    build_targets,
    caption_conversation,
    pad_text_batch,
    render_text_example,
)
from nanochat_vlm.vlm_inference import generate_caption_with_prefix, model_dtype
from nanochat_vlm.vlm_metrics import compute_caption_metrics, sentence_bleu4


@dataclass
class EvalConfig:
    prompt: str = "Describe the image."
    max_text_len: int = 256
    max_new_tokens: int = 32
    temperature: float = 0.0
    top_k: int | None = None
    seed: int = 42
    batch_size: int = 8
    bootstrap_samples: int = 1000
    metrics: tuple = ("bleu4", "cider")
    include_shuffled_captioning: bool = True
    corruptions: tuple = ("blank", "noise", "blur", "crop", "occlude", "flip")
    retrieval_candidates_per_image: int = 1
    retrieval_include_random_adapter: bool = False


def _autocast(device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def iter_batches(samples, batch_size):
    batch = []
    for sample in samples:
        batch.append(sample)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _conversation(sample, prompt):
    captions = sample.get("captions")
    if captions:
        return caption_conversation(captions[0], prompt)
    return sample["conversation"]


def _prepare_text(tokenizer, samples, prompt, max_text_len):
    examples = [
        render_text_example(tokenizer, _conversation(sample, prompt), max_tokens=max_text_len)
        for sample in samples
    ]
    return pad_text_batch(tokenizer, examples)


def _image_prefixes(model, vision_encoder, adapter, images):
    images = images.to(next(model.parameters()).device, dtype=torch.float32)
    with torch.no_grad():
        features = vision_encoder(images)
        prefix = adapter(features)
    return prefix.to(dtype=model_dtype(model))


def _batch_text_losses(
    model,
    tokenizer,
    samples,
    prefix,
    prompt,
    max_text_len,
    token_bytes,
    device,
):
    text_ids, text_mask = _prepare_text(tokenizer, samples, prompt, max_text_len)
    text_ids = text_ids.to(device)
    text_mask = text_mask.to(device)
    prefix_len = 0 if prefix is None else prefix.size(1)
    text_embeds = model.transformer.wte(text_ids)
    if prefix is None:
        inputs_embeds = text_embeds
    else:
        inputs_embeds = torch.cat([prefix.to(text_embeds.dtype), text_embeds], dim=1)
    model_ids = build_model_ids(tokenizer, text_ids, prefix_len)
    targets = build_targets(text_ids, text_mask, prefix_len)
    with _autocast(device):
        loss2d = model(
            inputs_embeds=inputs_embeds,
            idx=model_ids,
            targets=targets,
            loss_reduction="none",
        )
    loss2d = loss2d.view(targets.shape)
    valid = targets >= 0
    safe_targets = torch.where(valid, targets, torch.zeros_like(targets))
    num_bytes = token_bytes[safe_targets]
    count_mask = valid & (num_bytes > 0)
    nll = (loss2d * count_mask).sum(dim=1)
    num_bytes = (num_bytes * count_mask).sum(dim=1)
    num_tokens = count_mask.sum(dim=1)
    return nll, num_bytes, num_tokens, loss2d, targets


def _mean_token_loss(total_nats, total_tokens):
    return total_nats / total_tokens if total_tokens else float("nan")


def bootstrap_ci(values, samples=1000, seed=42, statistic=np.mean):
    values = np.asarray(list(values), dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, values.size, size=(samples, values.size))
    stats = statistic(values[indices], axis=1)
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def evaluate_caption_loss(
    model,
    tokenizer,
    vision_encoder,
    adapter,
    samples,
    token_bytes,
    config=EvalConfig(),
    device=None,
):
    device = device or next(model.parameters()).device
    token_bytes = token_bytes.to(device).long()
    per_example = []
    total_nats = 0.0
    total_tokens = 0
    total_bytes = 0
    for batch in iter_batches(samples, config.batch_size):
        images = torch.stack([sample["image"] for sample in batch])
        prefix = _image_prefixes(model, vision_encoder, adapter, images)
        nll, num_bytes, num_tokens, _, _ = _batch_text_losses(
            model, tokenizer, batch, prefix, config.prompt, config.max_text_len, token_bytes, device
        )
        total_nats += float(nll.sum().item())
        total_tokens += int(num_tokens.sum().item())
        total_bytes += int(num_bytes.sum().item())
        for index, sample in enumerate(batch):
            tokens = max(1, int(num_tokens[index].item()))
            per_example.append({
                "image_id": sample.get("image_id", str(len(per_example))),
                "nll": float(nll[index].item()),
                "num_tokens": tokens,
                "num_bytes": int(num_bytes[index].item()),
                "mean_nll": float(nll[index].item()) / tokens,
            })
    mean_nll = _mean_token_loss(total_nats, total_tokens)
    bpb = total_nats / (math.log(2) * total_bytes) if total_bytes else float("nan")
    per_example_nll = [example["mean_nll"] for example in per_example]
    metrics = {
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll) if math.isfinite(mean_nll) else float("nan"),
        "bpb": bpb,
        "median_nll": float(np.median(per_example_nll)) if per_example_nll else float("nan"),
        "mean_nll_ci95": bootstrap_ci(per_example_nll, config.bootstrap_samples, config.seed),
        "num_examples": len(per_example),
        "num_tokens": total_tokens,
        "num_bytes": total_bytes,
    }
    return {"metrics": metrics, "per_example": per_example}


def _corrupt_images(images, name, seed=0):
    if name == "blank":
        return torch.zeros_like(images)
    if name == "noise":
        generator = torch.Generator(device=images.device)
        generator.manual_seed(seed)
        return torch.randn(images.shape, generator=generator, device=images.device, dtype=images.dtype)
    if name == "blur":
        return F.avg_pool2d(images, kernel_size=9, stride=1, padding=4)
    if name == "crop":
        height, width = images.shape[-2], images.shape[-1]
        crop_h, crop_w = int(height * 0.7), int(width * 0.7)
        top, left = (height - crop_h) // 2, (width - crop_w) // 2
        cropped = images[..., top:top + crop_h, left:left + crop_w]
        return F.interpolate(cropped, size=(height, width), mode="bilinear", align_corners=False)
    if name == "occlude":
        result = images.clone()
        height, width = images.shape[-2], images.shape[-1]
        size = max(1, height // 3)
        top, left = (height - size) // 2, (width - size) // 2
        result[..., top:top + size, left:left + size] = 0.0
        return result
    if name == "flip":
        return torch.flip(images, dims=[3])
    raise ValueError(f"Unknown corruption: {name}")


def _random_adapter(vision_encoder, model, seed, device):
    torch.manual_seed(seed)
    adapter = ImagePrefixAdapter(vision_encoder.vision_dim, model.config.n_embd).to(device)
    adapter.eval()
    return adapter


def evaluate_ablations(
    model,
    tokenizer,
    vision_encoder,
    adapter,
    samples,
    token_bytes,
    config=EvalConfig(),
    device=None,
):
    device = device or next(model.parameters()).device
    token_bytes = token_bytes.to(device).long()
    random_adapter = _random_adapter(vision_encoder, model, config.seed, device)
    totals = {}
    per_example = []
    shuffled_available = True

    def add(variant, nll, tokens):
        entry = totals.setdefault(variant, {"nats": 0.0, "tokens": 0})
        entry["nats"] += float(nll.sum().item())
        entry["tokens"] += int(tokens.sum().item())

    for batch_index, batch in enumerate(iter_batches(samples, config.batch_size)):
        images = torch.stack([sample["image"] for sample in batch]).to(device)
        prefix = _image_prefixes(model, vision_encoder, adapter, images)
        nll, _, tokens, _, _ = _batch_text_losses(
            model, tokenizer, batch, prefix, config.prompt, config.max_text_len, token_bytes, device
        )
        add("correct", nll, tokens)
        for index, sample in enumerate(batch):
            per_example.append({
                "image_id": sample.get("image_id", str(len(per_example))),
                "correct_nll": float(nll[index].item()) / max(1, int(tokens[index].item())),
            })

        nll_no_image, _, tokens_no_image, _, _ = _batch_text_losses(
            model, tokenizer, batch, None, config.prompt, config.max_text_len, token_bytes, device
        )
        add("no_image", nll_no_image, tokens_no_image)

        for corruption in config.corruptions:
            corrupted = _corrupt_images(images, corruption, seed=config.seed + batch_index)
            prefix_corrupt = _image_prefixes(model, vision_encoder, adapter, corrupted)
            nll_c, _, tokens_c, _, _ = _batch_text_losses(
                model, tokenizer, batch, prefix_corrupt, config.prompt, config.max_text_len, token_bytes, device
            )
            add(corruption, nll_c, tokens_c)

        prefix_random = _image_prefixes(model, vision_encoder, random_adapter, images)
        nll_r, _, tokens_r, _, _ = _batch_text_losses(
            model, tokenizer, batch, prefix_random, config.prompt, config.max_text_len, token_bytes, device
        )
        add("random_adapter", nll_r, tokens_r)

        if len(batch) > 1:
            shuffled_prefix = prefix.roll(1, dims=0)
            nll_s, _, tokens_s, _, _ = _batch_text_losses(
                model, tokenizer, batch, shuffled_prefix, config.prompt, config.max_text_len, token_bytes, device
            )
            add("shuffled", nll_s, tokens_s)
        else:
            shuffled_available = False

    metrics = {
        variant: _mean_token_loss(entry["nats"], entry["tokens"])
        for variant, entry in totals.items()
    }
    correct = metrics.get("correct", float("nan"))
    metrics["image_gain"] = metrics.get("no_image", float("nan")) - correct
    metrics["blank_gain"] = metrics.get("blank", float("nan")) - correct
    if shuffled_available and "shuffled" in metrics:
        metrics["instance_gain"] = metrics["shuffled"] - correct
    else:
        metrics["instance_gain"] = float("nan")
    metrics["num_examples"] = len(per_example)
    return {"metrics": metrics, "per_example": per_example}


def _caption_for_sample(model, tokenizer, vision_encoder, adapter, sample, prefix, config):
    return generate_caption_with_prefix(
        model,
        tokenizer,
        prefix,
        prompt=config.prompt,
        max_tokens=config.max_new_tokens,
        temperature=config.temperature,
        top_k=config.top_k,
        seed=config.seed,
    )[0]


def evaluate_captioning(
    model,
    tokenizer,
    vision_encoder,
    adapter,
    samples,
    config=EvalConfig(),
    device=None,
):
    device = device or next(model.parameters()).device
    predictions = []
    references = []
    shuffled_predictions = []
    per_example = []
    for batch in iter_batches(samples, config.batch_size):
        images = torch.stack([sample["image"] for sample in batch]).to(device)
        prefixes = _image_prefixes(model, vision_encoder, adapter, images)
        positions = list(range(len(batch)))
        if config.include_shuffled_captioning and len(batch) > 1:
            shuffled_positions = positions[1:] + positions[:1]
        else:
            shuffled_positions = None
        for position, sample in zip(positions, batch):
            prediction = _caption_for_sample(
                model, tokenizer, vision_encoder, adapter, sample, prefixes[position:position + 1], config
            )
            refs = sample["captions"]
            predictions.append(prediction)
            references.append(refs)
            per_example.append({
                "image_id": sample.get("image_id", str(len(per_example))),
                "prediction": prediction,
                "references": refs,
                "sentence_bleu4": sentence_bleu4(prediction, refs),
            })
            if shuffled_positions is not None:
                shuffled_predictions.append(
                    _caption_for_sample(
                        model,
                        tokenizer,
                        vision_encoder,
                        adapter,
                        sample,
                        prefixes[shuffled_positions[position]:shuffled_positions[position] + 1],
                        config,
                    )
                )
    metrics = compute_caption_metrics(predictions, references, config.metrics)
    metrics["num_examples"] = len(predictions)
    metrics["mean_sentence_bleu4"] = (
        float(np.mean([example["sentence_bleu4"] for example in per_example])) if per_example else float("nan")
    )
    if shuffled_predictions:
        shuffled = compute_caption_metrics(shuffled_predictions, references, config.metrics)
        metrics["shuffled"] = shuffled
    return {"metrics": metrics, "per_example": per_example}


def _score_caption_batch(model, tokenizer, prefix, text_ids, text_mask):
    prefix_len = prefix.size(1)
    prefix = prefix.expand(text_ids.size(0), -1, -1)
    text_embeds = model.transformer.wte(text_ids)
    inputs_embeds = torch.cat([prefix.to(text_embeds.dtype), text_embeds], dim=1)
    model_ids = build_model_ids(tokenizer, text_ids, prefix_len)
    targets = build_targets(text_ids, text_mask, prefix_len)
    with _autocast(text_ids.device):
        loss2d = model(
            inputs_embeds=inputs_embeds,
            idx=model_ids,
            targets=targets,
            loss_reduction="none",
        )
    loss2d = loss2d.view(targets.shape)
    valid = targets >= 0
    return -(loss2d * valid).sum(dim=1)


def _score_matrix(
    model,
    tokenizer,
    prefixes,
    candidates,
    candidate_text_ids,
    candidate_text_mask,
    config,
    device,
    score_batch_size=64,
):
    num_images = prefixes.size(0)
    num_candidates = len(candidates)
    scores = np.empty((num_images, num_candidates), dtype=np.float32)
    for image_index in range(num_images):
        prefix = prefixes[image_index:image_index + 1]
        for start in range(0, num_candidates, score_batch_size):
            end = min(num_candidates, start + score_batch_size)
            batch_ids = candidate_text_ids[start:end].to(device)
            batch_mask = candidate_text_mask[start:end].to(device)
            values = _score_caption_batch(model, tokenizer, prefix, batch_ids, batch_mask)
            scores[image_index, start:end] = values.float().cpu().numpy()
    return scores


def _retrieval_metrics(scores, positive_indices):
    num_images, num_candidates = scores.shape
    image_ranks = []
    for image_index in range(num_images):
        order = np.argsort(-scores[image_index])
        matching = np.where(positive_indices[order] == image_index)[0]
        if matching.size:
            image_ranks.append(int(matching[0]) + 1)
    text_ranks = []
    for candidate_index in range(num_candidates):
        image_index = positive_indices[candidate_index]
        order = np.argsort(-scores[:, candidate_index])
        matching = np.where(order == image_index)[0]
        if matching.size:
            text_ranks.append(int(matching[0]) + 1)
    metrics = {}
    for k in (1, 5, 10):
        metrics[f"i2t_r{k}"] = (
            float(np.mean([rank <= k for rank in image_ranks])) if image_ranks else float("nan")
        )
        metrics[f"t2i_r{k}"] = (
            float(np.mean([rank <= k for rank in text_ranks])) if text_ranks else float("nan")
        )
    metrics["num_images"] = num_images
    metrics["num_candidates"] = num_candidates
    metrics["i2t_chance"] = 1.0 / num_candidates if num_candidates else float("nan")
    metrics["t2i_chance"] = 1.0 / num_images if num_images else float("nan")
    return metrics, image_ranks


def evaluate_retrieval(
    model,
    tokenizer,
    vision_encoder,
    adapter,
    samples,
    config=EvalConfig(),
    device=None,
):
    device = device or next(model.parameters()).device
    samples = list(samples)
    if not samples:
        raise ValueError("Retrieval needs at least one sample")
    images = torch.stack([sample["image"] for sample in samples]).to(device)
    prefixes = _image_prefixes(model, vision_encoder, adapter, images)

    candidates = []
    for image_index, sample in enumerate(samples):
        for caption in sample["captions"][:config.retrieval_candidates_per_image]:
            candidates.append((image_index, caption))
    if not candidates:
        raise ValueError("Retrieval candidate pool is empty; check retrieval_candidates_per_image")
    positive_indices = np.array([image_index for image_index, _ in candidates], dtype=np.int64)
    pseudo_samples = [{"captions": [caption]} for _, caption in candidates]
    candidate_text_ids, candidate_text_mask = _prepare_text(
        tokenizer, pseudo_samples, config.prompt, config.max_text_len
    )

    scores = _score_matrix(
        model, tokenizer, prefixes, candidates, candidate_text_ids, candidate_text_mask, config, device
    )
    metrics, image_ranks = _retrieval_metrics(scores, positive_indices)
    per_example = [
        {"image_id": sample.get("image_id", str(index)), "i2t_rank": rank}
        for index, (sample, rank) in enumerate(zip(samples, image_ranks))
    ]

    if config.retrieval_include_random_adapter:
        random_adapter = _random_adapter(vision_encoder, model, config.seed, device)
        random_prefixes = _image_prefixes(model, vision_encoder, random_adapter, images)
        random_scores = _score_matrix(
            model, tokenizer, random_prefixes, candidates, candidate_text_ids, candidate_text_mask, config, device
        )
        random_metrics, _ = _retrieval_metrics(random_scores, positive_indices)
        for key, value in random_metrics.items():
            metrics[f"random_{key}"] = value
    return {"metrics": metrics, "per_example": per_example}


def _flatten_metrics(metrics, prefix=""):
    rows = []
    for key, value in metrics.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            rows.extend(_flatten_metrics(value, prefix=f"{name}."))
        elif isinstance(value, (list, tuple)):
            rows.append((name, json.dumps(value)))
        else:
            rows.append((name, value))
    return rows


def result_to_markdown(result):
    lines = []
    meta = result.get("meta", {})
    if meta:
        lines.append("# VLM evaluation")
        lines.append("")
        lines.append("| Setting | Value |")
        lines.append("| --- | --- |")
        for key, value in meta.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value)
            lines.append(f"| `{key}` | {value} |")
        lines.append("")
    lines.append("## Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("| --- | --- |")
    for key, value in _flatten_metrics(result.get("metrics", {})):
        if isinstance(value, float):
            value = f"{value:.6f}"
        lines.append(f"| `{key}` | {value} |")
    per_example = result.get("per_example", [])
    if isinstance(per_example, dict):
        lines.append("")
        lines.append("## Per-example counts")
        lines.append("")
        lines.append("| Task | Rows |")
        lines.append("| --- | --- |")
        for task, rows in per_example.items():
            lines.append(f"| `{task}` | {len(rows)} |")
    elif per_example:
        lines.append("")
        lines.append(f"## Per-example preview ({len(per_example)} rows)")
        lines.append("")
        lines.append("| Field | Value |")
        lines.append("| --- | --- |")
        for key, value in per_example[0].items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value)
            lines.append(f"| `{key}` | {value} |")
    return "\n".join(lines) + "\n"


def write_result_json(result, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)


def write_result_markdown(result, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        f.write(result_to_markdown(result))
