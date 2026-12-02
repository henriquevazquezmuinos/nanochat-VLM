import os
import sys
import tempfile

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.checkpoint_manager import (
    build_model,
    infer_model_config,
    load_checkpoint,
    save_checkpoint,
)
from nanochat_vlm.gpt import GPT, GPTConfig
from nanochat_vlm.tokenizer import RustBPETokenizer
from nanochat_vlm.tokenizer_vlm import SPECIAL_TOKENS_VLM

texts = ["a small checkpoint", "the model has layers", "vision and language"]
tokenizer = RustBPETokenizer.train_from_iterator(texts, vocab_size=300, special_tokens=SPECIAL_TOKENS_VLM)

with tempfile.TemporaryDirectory() as tmp:
    tokenizer_dir = os.path.join(tmp, "tokenizer")
    tokenizer.save(tokenizer_dir)
    torch.save(torch.zeros(tokenizer.get_vocab_size(), dtype=torch.int32), os.path.join(tokenizer_dir, "token_bytes.pt"))

    config = GPTConfig(
        sequence_len=32,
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

    checkpoint_dir = os.path.join(tmp, "ckpt")
    save_checkpoint(checkpoint_dir, 0, model.state_dict(), None, {"step": 0, "model_config": config.__dict__})
    os.remove(os.path.join(checkpoint_dir, "meta_000000.json"))

    inferred = infer_model_config(model.state_dict(), sequence_len=32, vocab_size=tokenizer.get_vocab_size())
    assert inferred.n_layer == config.n_layer
    assert inferred.n_embd == config.n_embd
    assert inferred.vocab_size == config.vocab_size
    assert inferred.sequence_len == 32

    loaded, loaded_tokenizer, meta = build_model(
        checkpoint_dir,
        0,
        "cpu",
        "eval",
        tokenizer_dir=tokenizer_dir,
        sequence_len=32,
        config_overrides={"n_head": config.n_head, "n_kv_head": config.n_kv_head},
    )
    assert meta["inferred_config"] is True
    assert loaded.config.n_layer == config.n_layer
    assert loaded_tokenizer.get_vocab_size() == config.vocab_size
    ids = torch.randint(0, config.vocab_size, (1, 8))
    with torch.no_grad():
        logits = loaded(ids)
    assert logits.shape == (1, 8, config.vocab_size)

    corrupt_dir = os.path.join(tmp, "corrupt")
    os.makedirs(corrupt_dir)
    with open(os.path.join(corrupt_dir, "model_000001.pt"), "wb") as f:
        f.write(b"PK\x03\x04truncated")
    try:
        load_checkpoint(corrupt_dir, 1, "cpu")
    except RuntimeError as exc:
        assert "truncated or corrupted" in str(exc)
    else:
        raise AssertionError("truncated checkpoint should fail with a clear error")

print("OK: missing checkpoint metadata is inferred and corrupt checkpoints fail clearly")
