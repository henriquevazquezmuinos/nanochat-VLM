"""VLM special-token definitions and tokenizer helpers."""

from nanochat_vlm.tokenizer import SPECIAL_TOKENS

VISION_SPECIAL_TOKENS = [
    "<|image|>",
]

SPECIAL_TOKENS_VLM = SPECIAL_TOKENS + VISION_SPECIAL_TOKENS

assert SPECIAL_TOKENS_VLM[:len(SPECIAL_TOKENS)] == SPECIAL_TOKENS
assert len(set(SPECIAL_TOKENS_VLM)) == len(SPECIAL_TOKENS_VLM)


def get_vision_token_ids(tokenizer):
    specials = set(tokenizer.get_special_tokens())
    return [tokenizer.encode_special(t) for t in VISION_SPECIAL_TOKENS if t in specials]
