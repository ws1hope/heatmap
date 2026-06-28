"""Smoke test: every registered CAM method should run end-to-end on ResNet-18.

We don't download ImageNet weights here (CI-friendly) — we use the default
weights once if available, otherwise random init. The CAM correctness is not
what we're verifying; we're verifying that every method's plumbing in our
registry and runner is wired correctly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cam_engine.registry import list_methods
from cam_engine.runner import run_cam


@pytest.fixture(scope="module")
def model() -> torch.nn.Module:
    from torchvision.models import resnet18

    # Random init is fine for plumbing tests; avoids network in offline CI.
    m = resnet18(weights=None).eval()
    return m


@pytest.fixture(scope="module")
def input_tensor() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(1, 3, 224, 224)


@pytest.mark.parametrize("spec", list_methods(), ids=lambda s: s.key)
def test_method_runs(spec, model, input_tensor):
    target_layer = model.layer4[-1]

    if spec.key == "segeigencam":
        pytest.skip("designed for segmentation; classification head shape mismatch")
    if spec.is_meta:
        pytest.skip("meta methods exercised through the refine flag in /single")

    grayscale = run_cam(
        method_key=spec.key,
        model=model,
        input_tensor=input_tensor,
        target_class=0,
        target_layers=[target_layer],
    )

    assert isinstance(grayscale, np.ndarray)
    assert grayscale.ndim == 2
    assert grayscale.shape == (224, 224)
    assert grayscale.dtype == np.float32
    assert 0.0 <= float(grayscale.min()) and float(grayscale.max()) <= 1.0 + 1e-5
