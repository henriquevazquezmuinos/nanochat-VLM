"""Data helpers for continuous-prefix multimodal training."""

import json
import os

import torch
from torch.utils.data import Dataset


def caption_conversation(caption, prompt="Describe the image."):
    return {
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": caption},
        ]
    }


class SyntheticImageCaptionDataset(Dataset):
    CLASSES = [
        ((1.0, 0.0, 0.0), "A solid red image."),
        ((0.0, 1.0, 0.0), "A solid green image."),
        ((0.0, 0.0, 1.0), "A solid blue image."),
        ((1.0, 1.0, 1.0), "A solid white image."),
    ]

    def __init__(self, size=64, image_size=224, prompt="Describe the image."):
        self.size = size
        self.image_size = image_size
        self.prompt = prompt

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        generator = torch.Generator()
        generator.manual_seed(idx)
        color, caption = self.CLASSES[idx % len(self.CLASSES)]
        base = torch.tensor(color, dtype=torch.float32).view(3, 1, 1)
        noise = 0.05 * torch.rand(3, self.image_size, self.image_size, generator=generator)
        image = (base + noise).clamp(0.0, 1.0)
        return {
            "image": image,
            "conversation": caption_conversation(caption, self.prompt),
        }


class JsonlImageCaptionDataset(Dataset):
    def __init__(self, manifest_path, image_size=224, prompt="Describe the image."):
        from PIL import Image

        self.image_cls = Image
        self.image_size = image_size
        self.root = os.path.dirname(os.path.abspath(manifest_path))
        self.prompt = prompt
        with open(manifest_path) as f:
            self.records = [json.loads(line) for line in f if line.strip()]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_path = record["image"]
        if not os.path.isabs(image_path):
            image_path = os.path.join(self.root, image_path)
        from nanochat_vlm.vision import preprocess_image

        with self.image_cls.open(image_path) as image:
            image = preprocess_image(image.convert("RGB"), self.image_size)
        return {
            "image": image,
            "conversation": caption_conversation(record["caption"], self.prompt),
        }


def render_text_example(tokenizer, conversation, max_tokens=2048):
    return tokenizer.render_conversation(conversation, max_tokens=max_tokens)


def render_generation_prompt(tokenizer, prompt):
    """Build the chat prefix that primes the assistant after an image prefix."""
    ids = [tokenizer.get_bos_token_id()]
    ids.append(tokenizer.encode_special("<|user_start|>"))
    ids.extend(tokenizer.encode(prompt))
    ids.append(tokenizer.encode_special("<|user_end|>"))
    ids.append(tokenizer.encode_special("<|assistant_start|>"))
    return ids


def pad_text_batch(tokenizer, examples, pad_token_id=None):
    lengths = [len(ids) for ids, _ in examples]
    max_len = max(lengths)
    pad_token_id = tokenizer.get_bos_token_id() if pad_token_id is None else pad_token_id
    text_ids = torch.full((len(examples), max_len), pad_token_id, dtype=torch.long)
    text_mask = torch.zeros((len(examples), max_len), dtype=torch.long)
    for row, (ids, mask) in enumerate(examples):
        length = len(ids)
        text_ids[row, :length] = torch.tensor(ids, dtype=torch.long)
        text_mask[row, :length] = torch.tensor(mask, dtype=torch.long)
    return text_ids, text_mask


def build_model_ids(tokenizer, text_ids, prefix_len):
    """Build token ids matching a continuous image prefix.

    Newer nanochat checkpoints use token-indexed value embeddings, so the model
    needs an id for every position even when the prefix is supplied as
    continuous embeddings. Use the reserved image token for all prefix slots.
    """
    if prefix_len <= 0:
        return text_ids
    try:
        image_token_id = tokenizer.encode_special("<|image|>")
    except Exception:
        image_token_id = tokenizer.get_bos_token_id()
    if image_token_id is None:
        image_token_id = tokenizer.get_bos_token_id()
    prefix_ids = torch.full(
        (text_ids.size(0), prefix_len),
        image_token_id,
        dtype=torch.long,
        device=text_ids.device,
    )
    return torch.cat([prefix_ids, text_ids], dim=1)


def build_targets(text_ids, text_mask, prefix_len):
    batch_size, text_len = text_ids.shape
    targets = torch.full(
        (batch_size, prefix_len + text_len),
        -1,
        dtype=torch.long,
        device=text_ids.device,
    )
    if text_len > 1:
        next_mask = text_mask[:, 1:].bool()
        next_ids = text_ids[:, 1:]
        supervised = torch.where(next_mask, next_ids, torch.full_like(next_ids, -1))
        targets[:, prefix_len:prefix_len + text_len - 1] = supervised
    return targets


def combine_prefix_and_text(model, image_prefix, text_ids):
    text_embeds = model.transformer.wte(text_ids)
    if image_prefix.dtype != text_embeds.dtype:
        image_prefix = image_prefix.to(dtype=text_embeds.dtype)
    return torch.cat([image_prefix, text_embeds], dim=1)
