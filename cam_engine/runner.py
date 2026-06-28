"""Unified CAM runner.

The single entry-point `run_cam` accepts a method key, a torch model, the
preprocessed input tensor, the target class, and the chosen target layer.
It handles the small per-method quirks (FullGrad ignores target_layers,
RefineCAM wraps a base method) and returns a grayscale (H, W) float32 map
in [0, 1].
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from .registry import METHODS, CamMethodSpec, get_method


def _resolve_base_method_for_refine() -> type:
    # RefineCAM expects a base CAM class; default to GradCAM unless overridden.
    return METHODS["gradcam"].cls


def run_cam(
    method_key: str,
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    target_layers: list[nn.Module],
    reshape_transform=None,
    refine: bool = False,
    aug_smooth: bool = False,
    eigen_smooth: bool = False,
) -> np.ndarray:
    """Compute a CAM heatmap for one image and one class.

    Returns: np.ndarray of shape (H, W), dtype float32, values in [0, 1].
    """
    spec: CamMethodSpec = get_method(method_key)
    targets = [ClassifierOutputTarget(int(target_class))]

    # FullGrad picks its own layers internally — don't pass any.
    layers = [] if spec.overrides_target_layers else target_layers

    # Build the CAM instance, honoring the meta-method wrap if requested.
    if refine and not spec.is_meta:
        refine_spec = METHODS.get("refinecam")
        if refine_spec is None:
            raise RuntimeError("RefineCAM not available in this grad-cam install")
        cam_obj = refine_spec.cls(
            model=model,
            target_layers=layers,
            reshape_transform=reshape_transform,
            base_method=spec.cls,
        )
    else:
        kwargs: dict = {
            "model": model,
            "target_layers": layers,
            "reshape_transform": reshape_transform,
        }
        if spec.is_meta:
            kwargs["base_method"] = _resolve_base_method_for_refine()
        cam_obj = spec.cls(**kwargs)

    # The library's CAM classes implement __enter__/__exit__ to manage hooks;
    # we always use the context manager so hooks never leak between requests.
    ctx = cam_obj if hasattr(cam_obj, "__enter__") else nullcontext(cam_obj)
    # Only pass smooth flags when enabled — a few methods (notably FinerCAM)
    # don't accept aug_smooth on their forward signature.
    call_kwargs: dict = {"input_tensor": input_tensor, "targets": targets}
    if aug_smooth:
        call_kwargs["aug_smooth"] = True
    if eigen_smooth:
        call_kwargs["eigen_smooth"] = True
    with ctx as cam:
        grayscale = cam(**call_kwargs)
    # grayscale is (B, H, W); return the first sample.
    return np.asarray(grayscale[0], dtype=np.float32)
