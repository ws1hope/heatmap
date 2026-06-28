"""Image preprocessing and overlay rendering helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam.utils.image import show_cam_on_image

# ImageNet normalization — matches all torchvision pretrained weights.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image(path: str | Path, target_size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    """Read image from disk, resize, return (rgb_float01, rgb_uint8).

    rgb_float01: (H, W, 3) float32 in [0, 1] — for CAM overlay.
    rgb_uint8:   (H, W, 3) uint8 — for re-encoding the original.
    """
    img = Image.open(path).convert("RGB").resize((target_size, target_size), Image.BILINEAR)
    arr = np.asarray(img)
    return arr.astype(np.float32) / 255.0, arr


def pil_to_float01(img: Image.Image, target_size: int = 224) -> np.ndarray:
    """Resize a PIL image to (target_size, target_size) and return float01 RGB.

    Used by the Gradio app where the input is already a PIL Image.
    """
    img = img.convert("RGB").resize((target_size, target_size), Image.BILINEAR)
    return np.asarray(img).astype(np.float32) / 255.0


def to_input_tensor(rgb_float01: np.ndarray, device: torch.device) -> torch.Tensor:
    """Normalize an (H, W, 3) float01 image to a 4D model input."""
    x = (rgb_float01 - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))[None, ...]
    return torch.from_numpy(x.copy()).to(device).float()


def overlay_heatmap(
    rgb_float01: np.ndarray,
    grayscale: np.ndarray,
    image_weight: float = 0.5,
) -> np.ndarray:
    """Run the library's overlay (JET colormap by default) and return uint8 RGB."""
    out = show_cam_on_image(
        rgb_float01,
        grayscale,
        use_rgb=True,
        image_weight=image_weight,
    )
    return out  # already uint8


def save_png(arr_uint8: np.ndarray, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite expects BGR; arr is RGB.
    bgr = cv2.cvtColor(arr_uint8, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(dest), bgr)
    if not ok:
        raise RuntimeError(f"failed to write {dest}")


def save_grayscale_png(grayscale: np.ndarray, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = (np.clip(grayscale, 0.0, 1.0) * 255.0).astype(np.uint8)
    cv2.imwrite(str(dest), img)
