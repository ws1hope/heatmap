"""Pydantic request/response schemas."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


# ---------- /api/methods ----------

class MethodInfo(BaseModel):
    key: str
    display_name: str
    requires_grad: bool
    overrides_target_layers: bool
    is_meta: bool = False
    paper_url: Optional[str] = None
    notes: Optional[str] = None


# ---------- /api/models ----------

class ModelInfo(BaseModel):
    id: str
    display_name: str
    source: Literal["preset", "pytorch_upload", "onnx_upload"]
    architecture: str
    input_size: int = 224
    default_target_layer: Optional[str] = None
    reshape_kind: Literal["none", "vit", "swin"] = "none"
    supports_gradients: bool = True


# ---------- /api/images ----------

class ImageInfo(BaseModel):
    id: str
    url: str
    width: int
    height: int


# ---------- /api/cam/single ----------

class CamSingleRequest(BaseModel):
    image_id: str
    model_id: str
    method: str
    target_class: Optional[int] = Field(
        default=None,
        description="If None, uses the model's argmax for the input.",
    )
    target_layer: Optional[str] = Field(
        default=None,
        description="Override the default target layer for this model.",
    )
    refine: bool = Field(default=False, description="Wrap base method in RefineCAM.")
    aug_smooth: bool = False
    eigen_smooth: bool = False
    image_weight: float = 0.5


class Prediction(BaseModel):
    class_idx: int
    label: str
    score: float


class CamSingleResponse(BaseModel):
    method: str
    overlay_url: str
    heatmap_url: str
    target_class: int
    top5: list[Prediction]
    time_ms: int


# ---------- /api/cam/overview ----------

class CamOverviewRequest(BaseModel):
    image_id: str
    model_id: str
    methods: list[str]
    target_class: Optional[int] = None
    target_layer: Optional[str] = None
    refine: bool = False
    image_weight: float = 0.5


class CamOverviewResult(BaseModel):
    method: str
    display_name: str
    status: Literal["ok", "error", "skipped"]
    overlay_url: Optional[str] = None
    time_ms: Optional[int] = None
    error: Optional[str] = None


class CamOverviewResponse(BaseModel):
    target_class: int
    label: str
    results: list[CamOverviewResult]
