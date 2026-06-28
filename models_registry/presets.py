"""Curated preset models with sensible defaults for target_layers and reshape.

The id is what the frontend stores; calling `build(id)` produces a torch model
in eval mode plus the metadata the CAM runner needs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import torch
import torch.nn as nn
from torchvision import models as tvm

ReshapeKind = Literal["none", "vit", "swin"]


@dataclass(frozen=True)
class PresetSpec:
    id: str
    display_name: str
    architecture: str
    builder: Callable[[], nn.Module]
    target_layer_path: str       # dotted path resolved via _resolve_path
    reshape_kind: ReshapeKind = "none"
    input_size: int = 224
    imagenet_labels: bool = True


def _resnet18() -> nn.Module:
    return tvm.resnet18(weights=tvm.ResNet18_Weights.DEFAULT)


def _resnet50() -> nn.Module:
    return tvm.resnet50(weights=tvm.ResNet50_Weights.DEFAULT)


def _vit_b16() -> nn.Module:
    return tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.DEFAULT)


def _convnext_tiny() -> nn.Module:
    return tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)


def _swin_t() -> nn.Module:
    return tvm.swin_t(weights=tvm.Swin_T_Weights.DEFAULT)


def _efficientnet_b0() -> nn.Module:
    return tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.DEFAULT)


def _mobilenet_v3() -> nn.Module:
    return tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.DEFAULT)


def _densenet121() -> nn.Module:
    return tvm.densenet121(weights=tvm.DenseNet121_Weights.DEFAULT)


_PRESETS: list[PresetSpec] = [
    PresetSpec(
        id="resnet18",
        display_name="ResNet-18 (ImageNet)",
        architecture="resnet",
        builder=_resnet18,
        target_layer_path="layer4.-1",
    ),
    PresetSpec(
        id="resnet50",
        display_name="ResNet-50 (ImageNet)",
        architecture="resnet",
        builder=_resnet50,
        target_layer_path="layer4.-1",
    ),
    PresetSpec(
        id="vit_b_16",
        display_name="ViT-B/16 (ImageNet)",
        architecture="vit",
        builder=_vit_b16,
        # torchvision's ViT: encoder.layers.encoder_layer_11.ln_1
        target_layer_path="encoder.layers.-1.ln_1",
        reshape_kind="vit",
    ),
    PresetSpec(
        id="convnext_tiny",
        display_name="ConvNeXt-Tiny (ImageNet)",
        architecture="convnext",
        builder=_convnext_tiny,
        target_layer_path="features.-1",
    ),
    PresetSpec(
        id="swin_t",
        display_name="Swin-T (ImageNet)",
        architecture="swin",
        builder=_swin_t,
        # torchvision Swin: features[-1][-1].norm1
        target_layer_path="features.-1.-1.norm1",
        reshape_kind="swin",
    ),
    PresetSpec(
        id="efficientnet_b0",
        display_name="EfficientNet-B0 (ImageNet)",
        architecture="efficientnet",
        builder=_efficientnet_b0,
        target_layer_path="features.-1",
    ),
    PresetSpec(
        id="mobilenet_v3_large",
        display_name="MobileNet-V3 Large (ImageNet)",
        architecture="mobilenet",
        builder=_mobilenet_v3,
        target_layer_path="features.-1",
    ),
    PresetSpec(
        id="densenet121",
        display_name="DenseNet-121 (ImageNet)",
        architecture="densenet",
        builder=_densenet121,
        target_layer_path="features.norm5",
    ),
]


PRESETS: dict[str, PresetSpec] = {p.id: p for p in _PRESETS}


# Cache built models — they're large and we want to share across requests.
_MODEL_CACHE: dict[str, nn.Module] = {}


def get_preset(model_id: str) -> PresetSpec:
    if model_id not in PRESETS:
        raise KeyError(f"unknown preset model: {model_id}")
    return PRESETS[model_id]


def load_preset(model_id: str, device: torch.device) -> nn.Module:
    cache_key = f"{model_id}:{device.type}"
    if cache_key not in _MODEL_CACHE:
        spec = get_preset(model_id)
        model = spec.builder().to(device).eval()
        _MODEL_CACHE[cache_key] = model
    return _MODEL_CACHE[cache_key]


def resolve_layer(model: nn.Module, path: str) -> nn.Module:
    """Resolve a dotted path like 'features.-1.norm1' to a module.

    Integers are looked up via __getitem__ (works for nn.Sequential / lists);
    other segments are attribute access.
    """
    obj: object = model
    for part in path.split("."):
        if part == "":
            continue
        try:
            idx = int(part)
            obj = obj[idx]  # type: ignore[index]
        except ValueError:
            obj = getattr(obj, part)
    if not isinstance(obj, nn.Module):
        raise TypeError(f"path {path!r} resolved to non-Module {type(obj)}")
    return obj
