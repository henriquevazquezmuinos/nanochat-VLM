import json
import os
import sys
import tempfile

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.gpt import GPT, GPTConfig
from nanochat_vlm.projector import ImagePrefixAdapter
from nanochat_vlm.tokenizer import RustBPETokenizer
from nanochat_vlm.tokenizer_vlm import SPECIAL_TOKENS_VLM
from nanochat_vlm.vlm_eval import (
    EvalConfig,
    bootstrap_ci,
    evaluate_ablations,
    evaluate_caption_loss,
    evaluate_captioning,
    evaluate_retrieval,
    result_to_markdown,
    write_result_json,
    write_result_markdown,
)
from nanochat_vlm.vision import DummyVisionEncoder

texts = [
    "a red square",
    "a green square",
    "a blue square",
    "a white square",
    "describe the image please",
]
tokenizer = RustBPETokenizer.train_from_iterator(texts, vocab_size=300, special_tokens=SPECIAL_TOKENS_VLM)

config = GPTConfig(
    sequence_len=64,
    vocab_size=tokenizer.get_vocab_size(),
    n_layer=1,
    n_head=1,
    n_kv_head=1,
    n_embd=64,
)
with torch.device("meta"):
    model = GPT(config)
model.to_empty(device="cpu")
model.init_weights()
model.init_output_weights()
model.eval()
for param in model.parameters():
    param.requires_grad_(False)

encoder = DummyVisionEncoder(vision_dim=16, patch_size=16, image_size=32)
adapter = ImagePrefixAdapter(16, config.n_embd)
adapter.eval()

colors = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
captions = [["a red square"], ["a green square"], ["a blue square"], ["a white square"]]
samples = []
for index, (color, caption) in enumerate(zip(colors, captions)):
    image = torch.zeros(3, 32, 32)
    image[0] = color[0]
    image[1] = color[1]
    image[2] = color[2]
    samples.append({
        "image": image,
        "captions": caption,
        "image_id": f"img{index}",
    })

token_bytes = torch.ones(tokenizer.get_vocab_size(), dtype=torch.int32)
config_eval = EvalConfig(
    max_text_len=24,
    max_new_tokens=3,
    batch_size=2,
    bootstrap_samples=20,
    corruptions=("blank", "flip"),
    metrics=("bleu4",),
)

loss_result = evaluate_caption_loss(
    model, tokenizer, encoder, adapter, list(samples), token_bytes, config_eval
)
assert loss_result["metrics"]["num_examples"] == 4
assert loss_result["metrics"]["mean_nll"] > 0
assert len(loss_result["metrics"]["mean_nll_ci95"]) == 2
assert all("nll" in row for row in loss_result["per_example"])

ablation_result = evaluate_ablations(
    model, tokenizer, encoder, adapter, list(samples), token_bytes, config_eval
)
ablation_metrics = ablation_result["metrics"]
for key in ("correct", "no_image", "blank", "flip", "random_adapter", "shuffled"):
    assert key in ablation_metrics, key
for key in ("image_gain", "blank_gain", "instance_gain"):
    assert key in ablation_metrics, key
assert all(
    value == value for value in ablation_metrics.values()
), "ablation metrics should be finite"

caption_result = evaluate_captioning(
    model, tokenizer, encoder, adapter, list(samples), config_eval
)
assert caption_result["metrics"]["num_examples"] == 4
assert "bleu4" in caption_result["metrics"]
assert "shuffled" in caption_result["metrics"]
assert len(caption_result["per_example"]) == 4
assert all(row["prediction"] is not None for row in caption_result["per_example"])

retrieval_result = evaluate_retrieval(
    model, tokenizer, encoder, adapter, list(samples), config_eval
)
retrieval_metrics = retrieval_result["metrics"]
assert retrieval_metrics["num_images"] == 4
assert retrieval_metrics["num_candidates"] == 4
for key in ("i2t_r1", "i2t_r5", "t2i_r1", "t2i_r5"):
    assert 0.0 <= retrieval_metrics[key] <= 1.0

low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0], samples=50, seed=0)
assert low <= high

result = {
    "meta": {"dataset": "fixture", "split": "test"},
    "metrics": {
        "caption_loss": loss_result["metrics"],
        "ablations": ablation_result["metrics"],
        "captioning": caption_result["metrics"],
        "retrieval": retrieval_metrics,
    },
    "per_example": {"caption_loss": loss_result["per_example"]},
}
markdown = result_to_markdown(result)
assert "caption_loss.mean_nll" in markdown
assert "Per-example counts" in markdown

with tempfile.TemporaryDirectory() as tmp:
    json_path = os.path.join(tmp, "eval", "result.json")
    md_path = os.path.join(tmp, "eval", "result.md")
    write_result_json(result, json_path)
    write_result_markdown(result, md_path)
    with open(json_path) as f:
        loaded = json.load(f)
    assert loaded["meta"]["dataset"] == "fixture"
    assert os.path.exists(md_path)

print("OK: caption loss, ablations, captioning, retrieval, and reports work")
