import io
import os
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.vlm_datasets import iter_caption_files, normalize_split


def make_image_bytes(color):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 24), color=color).save(buffer, format="PNG")
    return buffer.getvalue()


def write_parquet(path, caption_field, rows):
    image_type = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    table = pa.table({
        "image": pa.array(
            [{"bytes": make_image_bytes(row["color"]), "path": f"{row['filename']}.png"} for row in rows],
            type=image_type,
        ),
        "filename": pa.array([row["filename"] for row in rows], type=pa.string()),
        "split": pa.array([row["split"] for row in rows], type=pa.string()),
        caption_field: pa.array([row["captions"] for row in rows], type=pa.list_(pa.string())),
    })
    pq.write_table(table, path)


with tempfile.TemporaryDirectory() as tmp:
    flickr_path = os.path.join(tmp, "flickr.parquet")
    write_parquet(flickr_path, "caption", [
        {"filename": "a.jpg", "split": "train", "color": (255, 0, 0), "captions": ["a red image", "red"]},
        {"filename": "b.jpg", "split": "test", "color": (0, 255, 0), "captions": ["a green image"]},
        {"filename": "c.jpg", "split": "test", "color": (0, 0, 255), "captions": ["a blue image"]},
    ])

    rows = list(iter_caption_files(
        [flickr_path],
        caption_field="caption",
        image_id_field="filename",
        split_field="split",
        split_value="test",
    ))
    assert len(rows) == 2
    assert [row["image_id"] for row in rows] == ["b.jpg", "c.jpg"]
    assert rows[0]["captions"] == ["a green image"]
    assert rows[0]["image"].size == (32, 24)
    assert rows[0]["image"].mode == "RGB"

    coco_path = os.path.join(tmp, "coco.parquet")
    write_parquet(coco_path, "sentences_raw", [
        {"filename": "1.jpg", "split": "test", "color": (255, 255, 255),
         "captions": ["A white surface.", "Nothing here."]},
    ])
    coco_rows = list(iter_caption_files(
        [coco_path],
        caption_field="sentences_raw",
        image_id_field="filename",
    ))
    assert len(coco_rows) == 1
    assert coco_rows[0]["captions"] == ["A white surface.", "Nothing here."]
    assert coco_rows[0]["image_id"] == "1.jpg"

    limited = list(iter_caption_files([flickr_path], caption_field="caption", max_items=1))
    assert len(limited) == 1

assert normalize_split("validation") == "val"
assert normalize_split("test") == "test"

print("OK: local parquet caption streaming handles COCO and Flickr30k schemas")
