import os
import sys

import torch
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from nanochat_vlm.projector import ImagePrefixAdapter
from nanochat_vlm.vision import (
    CLIP_MEAN,
    CLIP_STD,
    DummyVisionEncoder,
    build_vision_encoder,
    freeze_module,
    preprocess_image,
)

image = Image.new("RGB", (320, 240), color=(10, 120, 200))
tensor = preprocess_image(image, image_size=224)
assert tensor.shape == (3, 224, 224)
assert tensor.dtype == torch.float32
assert torch.isfinite(tensor).all()
# channel 0 of a mostly blue image should be darker than channel 2 after normalization
assert tensor[0].mean() < tensor[2].mean()

encoder = DummyVisionEncoder(vision_dim=64, patch_size=16, image_size=64)
features = encoder(torch.randn(2, 3, 64, 64))
assert features.shape == (2, encoder.num_patches, 64)

built = build_vision_encoder("dummy", vision_dim=32, patch_size=16, image_size=64)
assert built.vision_dim == 32
assert built.num_patches == 16

freeze_module(built)
assert all(not p.requires_grad for p in built.parameters())
assert not built.training

adapter = ImagePrefixAdapter(vision_dim=32, lm_dim=48)
prefix = adapter(features[..., :32])
assert prefix.shape == (2, built.num_patches + 2, 48)
assert torch.allclose(prefix[:, 0], adapter.image_start.expand(2, 48))

assert len(CLIP_MEAN) == 3 and len(CLIP_STD) == 3
print("OK: image preprocessing, dummy encoder, freezing, and prefix adapter work")
