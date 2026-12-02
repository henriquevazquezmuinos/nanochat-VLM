"""Smoke test for loading newer nanochat GPT checkpoints through the VLM path."""

import os
import sys
import tempfile

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm import checkpoint_manager
from nanochat_vlm.gpt import GPT, GPTConfig


torch.manual_seed(0)
config = GPTConfig(
    sequence_len=64,
    vocab_size=128,
    n_layer=4,
    n_head=2,
    n_kv_head=2,
    n_embd=64,
    window_pattern="SSL",
)

with torch.device("meta"):
    model = GPT(config)
model.to_empty(device="cpu")
model.init_weights()

state = model.state_dict()
expected = {
    "resid_lambdas",
    "x0_lambdas",
    "smear_gate.weight",
    "smear_lambda",
    "backout_lambda",
}
assert expected <= set(state), sorted(set(state) - expected)
assert any(key.startswith("value_embeds.") for key in state)
assert any(key.endswith("attn.ve_gate.weight") for key in state)

idx = torch.randint(0, config.vocab_size, (2, 16))
logits_from_ids = model(idx)
embeds = model.transformer.wte(idx)
logits_from_embeds = model(inputs_embeds=embeds, idx=idx)
assert torch.allclose(logits_from_ids, logits_from_embeds, atol=1e-5)

loss = model(inputs_embeds=embeds, idx=idx, targets=idx)
loss.backward()
assert loss.isfinite()


class DummyTokenizer:
    def get_vocab_size(self):
        return config.vocab_size


with tempfile.TemporaryDirectory() as tmp:
    checkpoint_manager.save_checkpoint(
        tmp,
        0,
        model.state_dict(),
        None,
        {"step": 0, "model_config": config.__dict__, "tokenizer_dir": "dummy"},
    )
    original = checkpoint_manager.get_tokenizer
    checkpoint_manager.get_tokenizer = lambda _dir=None: DummyTokenizer()
    try:
        loaded, _, _ = checkpoint_manager.build_model(
            tmp, 0, "cpu", "eval", tokenizer_dir="dummy"
        )
    finally:
        checkpoint_manager.get_tokenizer = original

    assert loaded.__class__.__module__ == "nanochat_vlm.gpt"
    with torch.no_grad():
        loaded_logits = loaded(inputs_embeds=embeds, idx=idx)
    assert torch.allclose(loaded_logits, logits_from_embeds, atol=1e-5)

print("OK: newer nanochat GPT checkpoints load through checkpoint_manager")
