# Creating a projector for the VLM model to project image features into the text embedding space.
# VisionProjector class (linear → LayerNorm) dims passed as constructor args

import torch
import torch.nn as nn


class VisionProjector(nn.Module):
    def __init__(self, vision_dim, lm_dim):
        super().__init__()
        self.proj = nn.Linear(vision_dim, lm_dim)
        self.norm = nn.LayerNorm(lm_dim)

    def forward(self, x):
        # x: (batch, num_patches, vision_dim) -> (batch, num_patches, lm_dim)
        return self.norm(self.proj(x))


class ImagePrefixAdapter(nn.Module):
    def __init__(self, vision_dim, lm_dim, projector=None):
        super().__init__()
        self.projector = projector if projector is not None else VisionProjector(vision_dim, lm_dim)
        self.image_start = nn.Parameter(torch.empty(lm_dim))
        self.image_end = nn.Parameter(torch.empty(lm_dim))
        nn.init.normal_(self.image_start, mean=0.0, std=1.0)
        nn.init.normal_(self.image_end, mean=0.0, std=1.0)

    def forward(self, vision_feats):
        batch_size = vision_feats.shape[0]
        start = self.image_start.view(1, 1, -1).expand(batch_size, -1, -1)
        end = self.image_end.view(1, 1, -1).expand(batch_size, -1, -1)
        patch_embeds = self.projector(vision_feats)
        return torch.cat([start, patch_embeds, end], dim=1)
