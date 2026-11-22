import os
import sys
import tempfile

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.checkpoint_manager import build_model, save_checkpoint
from nanochat_vlm.gpt import GPT, GPTConfig
from nanochat_vlm.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from nanochat_vlm.tokenizer_vlm import VISION_SPECIAL_TOKENS
from nanochat_vlm.vocab_expand import expand_checkpoint, expand_tokenizer

texts = [
    "Hello world, this is a small sample document.",
    "The quick brown fox jumps over the lazy dog.",
    "Vision language models fuse image and text tokens.",
    "Append-only vocabulary expansion preserves token ids.",
]

with tempfile.TemporaryDirectory() as tmp:
    old_tokenizer_dir = os.path.join(tmp, "tokenizer")
    new_tokenizer_dir = os.path.join(tmp, "tokenizer_vlm")

    tokenizer = RustBPETokenizer.train_from_iterator(
        texts,
        vocab_size=300,
        special_tokens=SPECIAL_TOKENS,
    )
    tokenizer.save(old_tokenizer_dir)
    torch.save(
        torch.zeros(tokenizer.get_vocab_size(), dtype=torch.int32),
        os.path.join(old_tokenizer_dir, "token_bytes.pt"),
    )

    old_special_ids = {
        name: tokenizer.encode_special(name) for name in SPECIAL_TOKENS
    }
    old_text_ids = tokenizer.encode("The quick brown fox")

    info = expand_tokenizer(
        old_tokenizer_dir,
        new_tokenizer_dir,
        new_special_tokens=VISION_SPECIAL_TOKENS,
    )
    new_tokenizer = RustBPETokenizer.from_directory(new_tokenizer_dir)

    assert new_tokenizer.get_vocab_size() == info["new_vocab_size"]
    assert new_tokenizer.get_vocab_size() == tokenizer.get_vocab_size() + len(VISION_SPECIAL_TOKENS)
    assert new_tokenizer.encode("The quick brown fox") == old_text_ids
    for name, token_id in old_special_ids.items():
        assert new_tokenizer.encode_special(name) == token_id
    for name in VISION_SPECIAL_TOKENS:
        assert new_tokenizer.encode_special(name) == info["added_special_tokens"][name]

    token_bytes = torch.load(os.path.join(new_tokenizer_dir, "token_bytes.pt"))
    assert token_bytes.numel() == new_tokenizer.get_vocab_size()
    for token_id in info["added_special_tokens"].values():
        assert token_bytes[token_id].item() == 0

    old_vocab_size = tokenizer.get_vocab_size()
    new_vocab_size = new_tokenizer.get_vocab_size()
    model_config = GPTConfig(
        sequence_len=16,
        vocab_size=old_vocab_size,
        n_layer=2,
        n_head=2,
        n_kv_head=2,
        n_embd=64,
    )
    with torch.device("meta"):
        model = GPT(model_config)
    model.to_empty(device="cpu")
    model.init_weights()
    model.init_output_weights()

    checkpoint_root = os.path.join(tmp, "base_checkpoints")
    checkpoint_dir = os.path.join(checkpoint_root, "d2")
    os.makedirs(checkpoint_dir)
    save_checkpoint(
        checkpoint_dir,
        0,
        model.state_dict(),
        None,
        {
            "step": 0,
            "model_config": model_config.__dict__,
            "user_config": {},
        },
    )

    expanded_checkpoint_dir = os.path.join(checkpoint_root, "d2_vlm")
    expand_checkpoint(
        checkpoint_dir,
        0,
        expanded_checkpoint_dir,
        new_vocab_size=new_vocab_size,
        tokenizer_dir=new_tokenizer_dir,
        old_tokenizer_vocab_size=old_vocab_size,
        new_special_tokens=VISION_SPECIAL_TOKENS,
    )

    old_model, _, _ = build_model(
        checkpoint_dir, 0, "cpu", "eval", tokenizer_dir=old_tokenizer_dir
    )
    new_model, loaded_tokenizer, meta = build_model(
        expanded_checkpoint_dir, 0, "cpu", "eval", tokenizer_dir=new_tokenizer_dir
    )
    assert new_model.config.vocab_size == new_vocab_size
    assert loaded_tokenizer.get_vocab_size() == new_vocab_size
    assert meta["vocab_expansion"]["old_model_vocab_size"] == old_vocab_size

    ids = torch.randint(0, old_vocab_size, (2, 8))
    with torch.no_grad():
        old_logits = old_model(ids)
        new_logits = new_model(ids)
    assert torch.allclose(old_logits, new_logits[..., :old_vocab_size], atol=1e-6)

print("OK: append-only tokenizer and checkpoint expansion preserve old ids and logits")
