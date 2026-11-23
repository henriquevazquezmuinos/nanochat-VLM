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
from nanochat_vlm.vlm_data import combine_prefix_and_text
from nanochat_vlm.vlm_metrics import corpus_bleu4, exact_match
from nanochat_vlm.vision import DummyVisionEncoder

texts = [
    "a red image",
    "a green image",
    "a blue image",
    "describe the image please",
]

tokenizer = RustBPETokenizer.train_from_iterator(texts, vocab_size=300, special_tokens=SPECIAL_TOKENS_VLM)
image_token = tokenizer.encode_special("<|image|>")
assert image_token >= 256

config = GPTConfig(
    sequence_len=64,
    vocab_size=tokenizer.get_vocab_size(),
    n_layer=2,
    n_head=2,
    n_kv_head=2,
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

encoder = DummyVisionEncoder(vision_dim=32, patch_size=16, image_size=64)
adapter = ImagePrefixAdapter(32, config.n_embd)
adapter.eval()

red = torch.zeros(1, 3, 64, 64)
red[:, 0] = 1.0
blue = torch.zeros(1, 3, 64, 64)
blue[:, 2] = 1.0

with torch.inference_mode():
    prefix_red = adapter(encoder(red))
    prefix_blue = adapter(encoder(blue))
    prompt = torch.tensor([[tokenizer.get_bos_token_id(), tokenizer.encode_special("<|user_start|>")]])
    logits_red = model(inputs_embeds=combine_prefix_and_text(model, prefix_red, prompt))
    logits_blue = model(inputs_embeds=combine_prefix_and_text(model, prefix_blue, prompt))
assert logits_red.shape[:2] == (1, prefix_red.size(1) + prompt.size(1))
assert logits_red.shape[-1] == config.vocab_size
assert not torch.allclose(logits_red, logits_blue), "image prefix should affect the LM"

from nanochat_vlm.vlm_inference import generate_caption, resolve_vision_config

image_tensor = torch.zeros(3, 64, 64)
image_tensor[0] = 1.0
caption, tokens = generate_caption(
    model,
    tokenizer,
    encoder,
    adapter,
    image_tensor,
    prompt="Describe the image.",
    max_tokens=6,
    temperature=0.0,
)
assert isinstance(caption, str)
assert isinstance(tokens, list) and len(tokens) <= 6
assert image_token not in tokens, "vision placeholder must be banned during sampling"

state = adapter.state_dict()
meta = {
    "vision_config": {
        "type": "dummy",
        "vision_dim": 32,
        "patch_size": 16,
        "image_size": 64,
        "num_patches": encoder.num_patches,
    }
}


class Args:
    vision_model = ""
    vision_model_name = ""
    vision_dim = 0
    patch_size = 16
    image_size = 224


resolved = resolve_vision_config(meta, state, Args)
assert resolved["name"] == "dummy"
assert resolved["vision_dim"] == 32
assert resolved["image_size"] == 64
assert resolved["num_patches"] == encoder.num_patches

with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "adapter_000001.pt")
    torch.save({"adapter": state, "step": 1}, path)
    with open(os.path.join(tmp, "meta_000001.json"), "w") as f:
        json.dump(meta, f)
    from nanochat_vlm.vlm_inference import load_adapter_checkpoint, load_adapter_metadata

    loaded_state, payload = load_adapter_checkpoint(path, "cpu")
    loaded_meta = load_adapter_metadata(path, payload)
    assert set(loaded_state) == set(state)
    assert loaded_meta["vision_config"]["vision_dim"] == 32

references = [["a red image on a table"], ["a green image on a chair"]]
predictions = ["a red image on a table", "a green image on a chair"]
assert corpus_bleu4(predictions, references) > 0.99
assert abs(exact_match(predictions + ["nope"], references + [["a blue image"]]) - 2 / 3) < 1e-9
assert corpus_bleu4(["completely unrelated words here"], [["a red image on a table"]]) == 0.0

print("OK: adapter conditioning, caption generation, adapter reload, and caption metrics work")
