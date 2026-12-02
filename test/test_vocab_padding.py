"""Loading checkpoints saved before GPT padded the vocabulary."""

import os
import sys
import tempfile

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm import checkpoint_manager
from nanochat_vlm.gpt import GPT, GPTConfig
from nanochat_vlm.vocab_expand import expand_checkpoint

torch.manual_seed(0)

config = GPTConfig(
    sequence_len=16,
    vocab_size=300,
    n_layer=4,
    n_head=2,
    n_kv_head=2,
    n_embd=64,
)
with torch.device("meta"):
    model = GPT(config)
model.to_empty(device="cpu")
model.init_weights()
model.init_output_weights()

# The model keeps padded rows (320) internally, but older checkpoints stored
# only `vocab_size` rows for the vocab-sized tensors.
padded_rows = model.transformer.wte.weight.shape[0]
assert padded_rows > config.vocab_size
vocab_keys = ["transformer.wte.weight", "lm_head.weight"]
vocab_keys.extend(
    key for key in model.state_dict() if key.startswith("value_embeds.")
)
unpadded_state = dict(model.state_dict())
for key in vocab_keys:
    unpadded_state[key] = unpadded_state[key][: config.vocab_size]

ids = torch.randint(0, config.vocab_size, (2, 8))
with torch.no_grad():
    expected_logits = model(ids)


class DummyTokenizer:
    def get_vocab_size(self):
        return config.vocab_size


with tempfile.TemporaryDirectory() as tmp:
    checkpoint_manager.save_checkpoint(
        tmp,
        0,
        unpadded_state,
        None,
        {"step": 0, "model_config": config.__dict__, "tokenizer_dir": "dummy"},
    )
    original = checkpoint_manager.get_tokenizer
    checkpoint_manager.get_tokenizer = lambda _dir=None: DummyTokenizer()
    try:
        loaded, _, _ = checkpoint_manager.build_model(
            tmp, 0, "cpu", "eval", tokenizer_dir="dummy"
        )
        assert loaded.transformer.wte.weight.shape[0] == padded_rows
        for key in vocab_keys:
            assert loaded.state_dict()[key].shape[0] == padded_rows

        with torch.no_grad():
            loaded_logits = loaded(ids)
        assert torch.allclose(loaded_logits, expected_logits, atol=1e-6)

        # Expanding an unpadded checkpoint must produce padded rows as well.
        expanded_dir = os.path.join(tmp, "expanded")
        meta = expand_checkpoint(
            tmp,
            0,
            expanded_dir,
            new_vocab_size=config.vocab_size + 1,
            tokenizer_dir="dummy",
        )
        expanded_data, _, _ = checkpoint_manager.load_checkpoint(
            expanded_dir, 0, "cpu"
        )
        for key in vocab_keys:
            assert expanded_data[key].shape[0] == ((config.vocab_size + 1 + 63) // 64) * 64
        assert meta["vocab_expansion"]["new_vocab_size"] == config.vocab_size + 1
    finally:
        checkpoint_manager.get_tokenizer = original

print("OK: unpadded checkpoints load and expand with the model's padded vocab size")