"""GET /api/methods — list every CAM method with its metadata."""

from __future__ import annotations

from fastapi import APIRouter

from ..cam_engine.registry import list_methods
from ..schemas import MethodInfo

router = APIRouter(tags=["methods"])


@router.get("/methods", response_model=list[MethodInfo])
def get_methods() -> list[MethodInfo]:
    return [
        MethodInfo(
            key=m.key,
            display_name=m.display_name,
            requires_grad=m.requires_grad,
            overrides_target_layers=m.overrides_target_layers,
            is_meta=m.is_meta,
            paper_url=m.paper_url or None,
            notes=m.notes or None,
        )
        for m in list_methods()
    ]
