"""Streaming COCO-captions and Flickr30k loaders backed by HuggingFace parquet."""

import io
import os
import random
from functools import lru_cache

import fsspec
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import IterableDataset, get_worker_info

from nanochat_vlm.vlm_data import caption_conversation
from nanochat_vlm.vision import preprocess_image

PARQUET_REVISION = "refs/convert/parquet"
IMAGE_BLOCK_SIZE = 16 * 1024 * 1024

DATASET_SPECS = {
    "coco": {
        "repos": {
            "train": "Multimodal-Fatima/COCO_captions_train",
            "val": "Multimodal-Fatima/COCO_captions_validation",
            "test": "Multimodal-Fatima/COCO_captions_test",
        },
        "caption_field": "sentences_raw",
        "image_id_field": "filename",
        "split_field": None,
    },
    "flickr30k": {
        "repos": {
            "train": "nlphuji/flickr30k",
            "val": "nlphuji/flickr30k",
            "test": "nlphuji/flickr30k",
        },
        "caption_field": "caption",
        "image_id_field": "filename",
        "split_field": "split",
    },
}

SPLIT_ALIASES = {
    "validation": "val",
    "valid": "val",
    "dev": "val",
    "train": "train",
    "val": "val",
    "test": "test",
}


def available_datasets():
    return sorted(DATASET_SPECS)


def normalize_split(split):
    if split not in SPLIT_ALIASES:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_ALIASES)}")
    return SPLIT_ALIASES[split]


def dataset_spec(name):
    if name not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset {name!r}; expected one of {available_datasets()}")
    return DATASET_SPECS[name]


def _hf_headers():
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


@lru_cache(maxsize=16)
def list_parquet_files(repo):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    files = api.list_repo_files(repo, repo_type="dataset", revision=PARQUET_REVISION)
    parquet_files = sorted(f for f in files if f.endswith(".parquet"))
    if not parquet_files:
        raise RuntimeError(f"No parquet files found for {repo} at revision {PARQUET_REVISION}")
    return tuple(
        f"https://huggingface.co/datasets/{repo}/resolve/refs%2Fconvert%2Fparquet/{path}"
        for path in parquet_files
    )


def _decode_image(value):
    if isinstance(value, Image.Image):
        return value
    if isinstance(value, dict):
        value = value.get("bytes") or value.get("path")
    if isinstance(value, (bytes, bytearray)):
        with Image.open(io.BytesIO(value)) as image:
            return image.convert("RGB")
    if isinstance(value, str):
        with Image.open(value) as image:
            return image.convert("RGB")
    raise TypeError(f"Unsupported image value of type {type(value)}")


def _open_parquet(path):
    if "://" in path and not path.startswith("file://"):
        return fsspec.open(path, "rb", block_size=IMAGE_BLOCK_SIZE, headers=_hf_headers())
    return open(path, "rb")


def iter_caption_files(
    files,
    caption_field="caption",
    image_id_field="filename",
    split_field=None,
    split_value=None,
    max_items=0,
    batch_size=8,
):
    """Iterate normalized caption rows from parquet files (local paths or URLs)."""
    yielded = 0
    columns = ["image", caption_field, image_id_field]
    if split_field is not None:
        columns.append(split_field)
    for path in files:
        with _open_parquet(path) as handle:
            parquet_file = pq.ParquetFile(handle)
            for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
                rows = batch.to_pylist()
                for row in rows:
                    if split_field is not None and row.get(split_field) != split_value:
                        continue
                    captions = row.get(caption_field) or []
                    if isinstance(captions, str):
                        captions = [captions]
                    captions = [c.strip() for c in captions if isinstance(c, str) and c.strip()]
                    if not captions:
                        continue
                    yield {
                        "image": _decode_image(row["image"]),
                        "captions": captions,
                        "image_id": str(row.get(image_id_field, yielded)),
                    }
                    yielded += 1
                    if max_items and yielded >= max_items:
                        return


def iter_caption_rows(name, split="test", max_items=0, batch_size=8):
    spec = dataset_spec(name)
    split = normalize_split(split)
    repo = spec["repos"][split]
    files = list_parquet_files(repo)
    split_field = spec["split_field"]
    split_value = split if split_field is not None else None
    return iter_caption_files(
        files,
        caption_field=spec["caption_field"],
        image_id_field=spec["image_id_field"],
        split_field=split_field,
        split_value=split_value,
        max_items=max_items,
        batch_size=batch_size,
    )


class HFImageCaptionIterable(IterableDataset):
    """Iterable image-caption dataset with optional DDP/worker sharding."""

    def __init__(
        self,
        name,
        split="train",
        image_size=224,
        max_items=0,
        shard=0,
        num_shards=1,
        seed=0,
        prompt="Describe the image.",
        caption_mode="random",
        batch_size=8,
    ):
        if num_shards < 1 or not (0 <= shard < num_shards):
            raise ValueError(f"Invalid shard {shard}/{num_shards}")
        if caption_mode not in ("first", "random"):
            raise ValueError("caption_mode must be 'first' or 'random'")
        self.name = name
        self.split = normalize_split(split)
        self.image_size = image_size
        self.max_items = max_items
        self.shard = shard
        self.num_shards = num_shards
        self.seed = seed
        self.prompt = prompt
        self.caption_mode = caption_mode
        self.batch_size = batch_size

    def __iter__(self):
        worker = get_worker_info()
        if worker is None:
            shard = self.shard
            num_shards = self.num_shards
        else:
            shard = self.shard * worker.num_workers + worker.id
            num_shards = self.num_shards * worker.num_workers
        for index, row in enumerate(iter_caption_rows(self.name, self.split, max_items=self.max_items, batch_size=self.batch_size)):
            if index % num_shards != shard:
                continue
            captions = row["captions"]
            if self.caption_mode == "random":
                rng = random.Random(self.seed + index)
                caption = captions[rng.randrange(len(captions))]
            else:
                caption = captions[0]
            yield {
                "image": preprocess_image(row["image"], self.image_size),
                "captions": captions,
                "image_id": row["image_id"],
                "conversation": caption_conversation(caption, self.prompt),
            }


def build_caption_dataset(name, **kwargs):
    return HFImageCaptionIterable(name, **kwargs)


def iter_eval_samples(name, split="test", image_size=224, max_items=0, prompt="Describe the image."):
    """Yield evaluation samples with all references and a rendered conversation."""
    for row in iter_caption_rows(name, split, max_items=max_items):
        yield {
            "image": preprocess_image(row["image"], image_size),
            "captions": row["captions"],
            "image_id": row["image_id"],
            "conversation": caption_conversation(row["captions"][0], prompt),
        }


def load_caption_example(name, split="test", index=0, image_size=224, prompt="Describe the image."):
    if index < 0:
        raise ValueError("index must be non-negative")
    for current, row in enumerate(iter_caption_rows(name, split, max_items=index + 1)):
        if current == index:
            return {
                "image": preprocess_image(row["image"], image_size),
                "captions": row["captions"],
                "image_id": row["image_id"],
                "conversation": caption_conversation(row["captions"][0], prompt),
            }
    raise IndexError(f"Index {index} is past the end of {name}/{split}")
