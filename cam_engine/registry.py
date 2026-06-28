"""CAM method registry — the single source of truth for which methods exist,
which need gradients, and which override target_layers.

Every entry maps directly to a class in `pytorch_grad_cam`. The frontend uses
this metadata to enable/disable UI controls (e.g. grey out gradient-based
methods when the loaded model is ONNX, hide target_layer picker for FullGrad).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Type

from pytorch_grad_cam import (
    AblationCAM,
    EigenCAM,
    EigenGradCAM,
    FinerCAM,
    FullGrad,
    GradCAM,
    GradCAMPlusPlus,
    HiResCAM,
    LayerCAM,
    RandomCAM,
    ScoreCAM,
    ShapleyCAM,
    XGradCAM,
)
from pytorch_grad_cam.base_cam import BaseCAM

# These two exist in the library but live in submodules — import defensively
# so a future rename doesn't break startup.
try:
    from pytorch_grad_cam import RefineCAM  # type: ignore
except ImportError:  # pragma: no cover - depends on grad-cam version
    RefineCAM = None  # type: ignore

try:
    from pytorch_grad_cam import SegEigenCAM  # type: ignore
except ImportError:  # pragma: no cover
    SegEigenCAM = None  # type: ignore


@dataclass(frozen=True)
class CamMethodSpec:
    key: str
    display_name: str
    cls: Type[BaseCAM]
    requires_grad: bool
    overrides_target_layers: bool = False
    is_meta: bool = False  # RefineCAM is a wrapper around another method
    paper_url: str = ""
    notes: str = ""
    extra_kwargs: dict = field(default_factory=dict)


def _build() -> dict[str, CamMethodSpec]:
    specs: list[CamMethodSpec] = [
        CamMethodSpec(
            key="gradcam",
            display_name="Grad-CAM",
            cls=GradCAM,
            requires_grad=True,
            paper_url="https://arxiv.org/abs/1610.02391",
        ),
        CamMethodSpec(
            key="hirescam",
            display_name="HiRes-CAM",
            cls=HiResCAM,
            requires_grad=True,
            paper_url="https://arxiv.org/abs/2011.08891",
        ),
        CamMethodSpec(
            key="gradcam++",
            display_name="Grad-CAM++",
            cls=GradCAMPlusPlus,
            requires_grad=True,
            paper_url="https://arxiv.org/abs/1710.11063",
        ),
        CamMethodSpec(
            key="xgradcam",
            display_name="XGrad-CAM",
            cls=XGradCAM,
            requires_grad=True,
            paper_url="https://arxiv.org/abs/2008.02312",
        ),
        CamMethodSpec(
            key="eigencam",
            display_name="Eigen-CAM",
            cls=EigenCAM,
            requires_grad=False,
            paper_url="https://arxiv.org/abs/2008.00299",
            notes="Gradient-free; usable with ONNX.",
        ),
        CamMethodSpec(
            key="eigengradcam",
            display_name="EigenGrad-CAM",
            cls=EigenGradCAM,
            requires_grad=True,
        ),
        CamMethodSpec(
            key="layercam",
            display_name="LayerCAM",
            cls=LayerCAM,
            requires_grad=True,
            paper_url="https://ieeexplore.ieee.org/document/9462463",
        ),
        CamMethodSpec(
            key="scorecam",
            display_name="Score-CAM",
            cls=ScoreCAM,
            requires_grad=False,
            paper_url="https://arxiv.org/abs/1910.01279",
            notes="Gradient-free; slower (many forward passes).",
        ),
        CamMethodSpec(
            key="ablationcam",
            display_name="Ablation-CAM",
            cls=AblationCAM,
            requires_grad=False,
            paper_url="https://openaccess.thecvf.com/content_WACV_2020/papers/Desai_Ablation-CAM_Visual_Explanations_for_Deep_Convolutional_Network_via_Gradient-free_Localization_WACV_2020_paper.pdf",
            notes="Gradient-free.",
        ),
        CamMethodSpec(
            key="fullgrad",
            display_name="FullGrad",
            cls=FullGrad,
            requires_grad=True,
            overrides_target_layers=True,
            paper_url="https://arxiv.org/abs/1905.00780",
            notes="Auto-selects all conv/BN layers with bias; ignores target_layer.",
        ),
        CamMethodSpec(
            key="shapleycam",
            display_name="Shapley-CAM",
            cls=ShapleyCAM,
            requires_grad=True,
            paper_url="https://arxiv.org/abs/2501.06261",
        ),
        CamMethodSpec(
            key="finercam",
            display_name="FinerCAM",
            cls=FinerCAM,
            requires_grad=True,
            paper_url="https://arxiv.org/abs/2501.11309",
        ),
        CamMethodSpec(
            key="randomcam",
            display_name="Random-CAM",
            cls=RandomCAM,
            requires_grad=False,
            notes="Random baseline — useful for sanity checks.",
        ),
    ]

    if SegEigenCAM is not None:
        specs.append(
            CamMethodSpec(
                key="segeigencam",
                display_name="SegEigen-CAM",
                cls=SegEigenCAM,
                requires_grad=False,
                notes="Designed for semantic segmentation; included for completeness.",
            )
        )

    if RefineCAM is not None:
        specs.append(
            CamMethodSpec(
                key="refinecam",
                display_name="RefineCAM (meta)",
                cls=RefineCAM,
                requires_grad=True,
                is_meta=True,
                notes="Aggregates a base CAM method across multiple layers.",
            )
        )

    return {s.key: s for s in specs}


METHODS: dict[str, CamMethodSpec] = _build()


def list_methods() -> list[CamMethodSpec]:
    return list(METHODS.values())


def get_method(key: str) -> CamMethodSpec:
    if key not in METHODS:
        raise KeyError(f"unknown CAM method: {key}")
    return METHODS[key]
