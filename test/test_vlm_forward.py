import os
import sys

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.gpt import GPT, GPTConfig
from nanochat_vlm.projector import ImagePrefixAdapter
from nanochat_vlm.vlm_data import build_targets, combine_prefix_and_text

torch.manual_seed(0)

model_config = GPTConfig(
    sequence_len=32,
    vocab_size=128,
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

ids = torch.randint(0, model_config.vocab_size, (2, 8))
with torch.no_grad():
    logits_from_ids = model(ids)
    text_embeds = model.transformer.wte(ids)
    logits_from_embeds = model(inputs_embeds=text_embeds, idx=ids)
assert torch.allclose(logits_from_ids, logits_from_embeds)

for param in model.parameters():
    param.requires_grad_(False)
model.eval()

adapter = ImagePrefixAdapter(vision_dim=32, lm_dim=model_config.n_embd)
vision_feats = torch.randn(2, 5, 32)
image_prefix = adapter(vision_feats)
assert image_prefix.shape == (2, 7, model_config.n_embd)

text_ids = torch.randint(0, model_config.vocab_size, (2, 8))
text_mask = torch.ones_like(text_ids)
inputs_embeds = combine_prefix_and_text(model, image_prefix, text_ids)
targets = build_targets(text_ids, text_mask, image_prefix.size(1))

assert inputs_embeds.shape == (2, 15, model_config.n_embd)
assert targets.shape == inputs_embeds.shape[:2]
assert (targets[:, :image_prefix.size(1)] == -1).all()
assert (targets[:, -1] == -1).all()
assert torch.equal(targets[:, image_prefix.size(1):-1], text_ids[:, 1:])

loss = model(inputs_embeds=inputs_embeds, targets=targets)
loss.backward()

assert loss.isfinite()
assert adapter.projector.proj.weight.grad is not None
assert adapter.projector.proj.weight.grad.norm().item() > 0
assert adapter.image_start.grad is not None
assert all(param.grad is None for param in model.parameters())

print("OK: inputs_embeds equivalence, image-prefix targets, and projector gradients work")
