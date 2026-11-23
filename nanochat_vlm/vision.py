"""Vision encoders and image preprocessing for VLM alignment."""

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


def preprocess_image(image, image_size=224, mean=CLIP_MEAN, std=CLIP_STD):
    """Convert a PIL image to a normalized CHW float tensor."""
    if isinstance(image, torch.Tensor):
        return image
    image = ImageOps.fit(image.convert("RGB"), (image_size, image_size), method=Image.BICUBIC)
    array = np.array(image, dtype=np.uint8, copy=True)
    tensor = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean) / std


class DummyVisionEncoder(nn.Module):
    def __init__(self, vision_dim=512, patch_size=16, image_size=224):
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError("image_size must be divisible by patch_size")
        self.vision_dim = vision_dim
        self.patch_size = patch_size
        self.image_size = image_size
        self.patches_per_side = image_size // patch_size
        self.num_patches = self.patches_per_side ** 2
        patch_dim = 3 * patch_size * patch_size
        self.proj = nn.Linear(patch_dim, vision_dim)

    def forward(self, images):
        batch_size, channels, height, width = images.shape
        if channels != 3:
            raise ValueError(f"Expected 3 image channels, got {channels}")
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size} images, got {height}x{width}"
            )
        patch_size = self.patch_size
        patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        patches = patches.reshape(batch_size, -1, channels * patch_size * patch_size)
        return self.proj(patches)


class CLIPVisionEncoder(nn.Module):
    """Frozen CLIP vision tower exposing patch tokens as (B, P, D)."""

    def __init__(self, model_name=DEFAULT_CLIP_MODEL):
        super().__init__()
        from transformers import CLIPModel

        self.model_name = model_name
        # Load the full CLIP checkpoint and keep only the vision tower so that
        # loading does not report the text tower as unexpected keys.
        self.model = CLIPModel.from_pretrained(model_name).vision_model
        config = self.model.config
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.vision_dim = config.hidden_size
        self.num_patches = (self.image_size // self.patch_size) ** 2
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.model.eval()

    def forward(self, images):
        outputs = self.model(pixel_values=images)
        hidden = outputs.last_hidden_state
        return hidden[:, 1:, :]


def build_vision_encoder(name="dummy", vision_dim=512, patch_size=16, image_size=224, model_name=None):
    if name == "dummy":
        return DummyVisionEncoder(
            vision_dim=vision_dim,
            patch_size=patch_size,
            image_size=image_size,
        )
    if name == "clip":
        return CLIPVisionEncoder(model_name or DEFAULT_CLIP_MODEL)
    raise ValueError(f"Unknown vision encoder: {name}")


def freeze_module(module):
    for param in module.parameters():
        param.requires_grad_(False)
    module.eval()
    return module
