"""Lazy access to ImageNet-1k class labels.

torchvision bundles `categories` in every pretrained weights' `.meta` dict —
we cache the list from ResNet50_Weights.DEFAULT once and reuse for every
preset that was trained on ImageNet-1k.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def imagenet_labels() -> list[str]:
    from torchvision.models import ResNet50_Weights

    cats = ResNet50_Weights.DEFAULT.meta.get("categories")
    if not cats:
        # Fallback: return numeric indices as strings.
        return [str(i) for i in range(1000)]
    return list(cats)


def label(idx: int) -> str:
    cats = imagenet_labels()
    if 0 <= idx < len(cats):
        return cats[idx]
    return f"class_{idx}"
