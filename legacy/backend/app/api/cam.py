"""POST /api/cam/single and /api/cam/overview.

Both share the same engine path:
  1. load image → preprocess → input tensor
  2. forward once to compute argmax/target_class and Top-5
  3. resolve target_layer via the preset's recipe (or user override)
  4. for each requested method, call run_cam(), render overlay, save PNG
"""

from __future__ import annotations

import time
import traceback
from pathlib import Path

import torch

from .. import storage
from ..cam_engine.image_ops import (
    load_image,
    overlay_heatmap,
    save_grayscale_png,
    save_png,
    to_input_tensor,
)
from ..cam_engine.labels import label as imagenet_label
from ..cam_engine.registry import get_method
from ..cam_engine.reshape import get_reshape_transform
from ..cam_engine.runner import run_cam
from ..models_registry.presets import get_preset, load_preset, resolve_layer
from ..schemas import (
    CamOverviewRequest,
    CamOverviewResponse,
    CamOverviewResult,
    CamSingleRequest,
    CamSingleResponse,
    Prediction,
)
from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["cam"], prefix="/cam")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_image(image_id: str) -> Path:
    p = storage.path_for("images", image_id)
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"image not found: {image_id}")
    return p


def _top5(logits: torch.Tensor) -> list[Prediction]:
    probs = torch.softmax(logits, dim=-1)[0]
    top = torch.topk(probs, k=min(5, probs.numel()))
    out: list[Prediction] = []
    for score, idx in zip(top.values.tolist(), top.indices.tolist()):
        out.append(Prediction(class_idx=int(idx), label=imagenet_label(int(idx)), score=float(score)))
    return out


def _prepare(image_id: str, model_id: str):
    """Common setup shared by /single and /overview."""
    img_path = _resolve_image(image_id)
    preset = get_preset(model_id)
    device = _device()
    model = load_preset(model_id, device)

    rgb01, _ = load_image(img_path, target_size=preset.input_size)
    x = to_input_tensor(rgb01, device)

    with torch.no_grad():
        logits = model(x)
    top5 = _top5(logits)
    argmax = int(torch.argmax(logits, dim=-1)[0].item())

    return preset, model, rgb01, x, argmax, top5


def _layer_list(preset, model, override: str | None) -> list[torch.nn.Module]:
    path = override if override else preset.target_layer_path
    return [resolve_layer(model, path)]


@router.post("/single", response_model=CamSingleResponse)
def cam_single(req: CamSingleRequest) -> CamSingleResponse:
    preset, model, rgb01, x, argmax, top5 = _prepare(req.image_id, req.model_id)
    target_class = req.target_class if req.target_class is not None else argmax

    try:
        spec = get_method(req.method)
    except KeyError:
        raise HTTPException(status_code=400, detail=f"unknown method {req.method}")

    layers = _layer_list(preset, model, req.target_layer)
    reshape = get_reshape_transform(preset.reshape_kind, preset.input_size)

    t0 = time.perf_counter()
    grayscale = run_cam(
        method_key=req.method,
        model=model,
        input_tensor=x,
        target_class=target_class,
        target_layers=layers,
        reshape_transform=reshape,
        refine=req.refine,
        aug_smooth=req.aug_smooth,
        eigen_smooth=req.eigen_smooth,
    )
    dt = int((time.perf_counter() - t0) * 1000)

    overlay = overlay_heatmap(rgb01, grayscale, image_weight=req.image_weight)
    overlay_name = f"{storage.new_id()}_{req.method}_overlay.png"
    heatmap_name = f"{storage.new_id()}_{req.method}_heat.png"
    save_png(overlay, storage.path_for("results", overlay_name))
    save_grayscale_png(grayscale, storage.path_for("results", heatmap_name))

    return CamSingleResponse(
        method=spec.display_name,
        overlay_url=storage.public_url("results", overlay_name),
        heatmap_url=storage.public_url("results", heatmap_name),
        target_class=target_class,
        top5=top5,
        time_ms=dt,
    )


@router.post("/overview", response_model=CamOverviewResponse)
def cam_overview(req: CamOverviewRequest) -> CamOverviewResponse:
    if not req.methods:
        raise HTTPException(status_code=400, detail="methods must be non-empty")

    preset, model, rgb01, x, argmax, _top5 = _prepare(req.image_id, req.model_id)
    target_class = req.target_class if req.target_class is not None else argmax

    layers = _layer_list(preset, model, req.target_layer)
    reshape = get_reshape_transform(preset.reshape_kind, preset.input_size)

    results: list[CamOverviewResult] = []
    for key in req.methods:
        try:
            spec = get_method(key)
        except KeyError:
            results.append(
                CamOverviewResult(method=key, display_name=key, status="error",
                                  error=f"unknown method: {key}")
            )
            continue

        t0 = time.perf_counter()
        try:
            grayscale = run_cam(
                method_key=key,
                model=model,
                input_tensor=x,
                target_class=target_class,
                target_layers=layers,
                reshape_transform=reshape,
                refine=req.refine,
            )
            overlay = overlay_heatmap(rgb01, grayscale, image_weight=req.image_weight)
            name = f"{storage.new_id()}_{key}_overlay.png"
            save_png(overlay, storage.path_for("results", name))
            dt = int((time.perf_counter() - t0) * 1000)
            results.append(
                CamOverviewResult(
                    method=key,
                    display_name=spec.display_name,
                    status="ok",
                    overlay_url=storage.public_url("results", name),
                    time_ms=dt,
                )
            )
        except Exception as exc:
            # One method failing must NOT block the others — the user gets
            # a partial grid with red-stamped error tiles for the failures.
            results.append(
                CamOverviewResult(
                    method=key,
                    display_name=spec.display_name,
                    status="error",
                    error=f"{type(exc).__name__}: {exc}",
                    time_ms=int((time.perf_counter() - t0) * 1000),
                )
            )
            traceback.print_exc()

    return CamOverviewResponse(
        target_class=target_class,
        label=imagenet_label(target_class),
        results=results,
    )
