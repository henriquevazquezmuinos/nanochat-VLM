"""Vision encoder placeholders for VLM alignment."""

import torch
import torch.nn as nn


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
