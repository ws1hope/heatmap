"""Reshape transforms for transformer-shaped activations.

torchvision ViT/Swin produce token-sequence activations that need reshaping
back to (B, C, H, W) before CAM aggregation. The grad-cam library ships these
helpers; we just pick the right one based on `reshape_kind`.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch


def _vit_reshape(height: int = 14, width: int = 14) -> Callable[[torch.Tensor], torch.Tensor]:
    def transform(tensor: torch.Tensor) -> torch.Tensor:
        # tensor: (B, 1+N, C) with leading class token
        result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
        return result.permute(0, 3, 1, 2)
    return transform


def _swin_reshape(height: int = 7, width: int = 7) -> Callable[[torch.Tensor], torch.Tensor]:
    def transform(tensor: torch.Tensor) -> torch.Tensor:
        # torchvision Swin: activations may already be (B, H, W, C) — handle both.
        if tensor.dim() == 4:
            # (B, H, W, C) → (B, C, H, W)
            return tensor.permute(0, 3, 1, 2)
        result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
        return result.permute(0, 3, 1, 2)
    return transform


def get_reshape_transform(
    kind: str, input_size: int = 224, patch_size: int = 16
) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    if kind == "vit":
        side = input_size // patch_size
        return _vit_reshape(side, side)
    if kind == "swin":
        # torchvision Swin-T downsamples by 32 → 7x7 at 224
        side = input_size // 32
        return _swin_reshape(side, side)
    return None
