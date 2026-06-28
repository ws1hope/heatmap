"""GET /api/models — preset list + uploaded models.

For MVP we only enumerate presets. Upload endpoints are stubbed for future
work (the SECURITY trade-off documented in models_registry/pytorch_loader.py
makes us hold this behind an explicit confirmation flow that's not yet built).
"""

from __future__ import annotations

from fastapi import APIRouter

from ..models_registry.presets import PRESETS
from ..schemas import ModelInfo

router = APIRouter(tags=["models"])


@router.get("/models", response_model=list[ModelInfo])
def get_models() -> list[ModelInfo]:
    out: list[ModelInfo] = []
    for spec in PRESETS.values():
        out.append(
            ModelInfo(
                id=spec.id,
                display_name=spec.display_name,
                source="preset",
                architecture=spec.architecture,
                input_size=spec.input_size,
                default_target_layer=spec.target_layer_path,
                reshape_kind=spec.reshape_kind,
                supports_gradients=True,
            )
        )
    return out
