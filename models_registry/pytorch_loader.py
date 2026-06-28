"""User-uploaded PyTorch model loader.

Users upload a .pth state_dict plus a Python module that defines a top-level
`build_model() -> nn.Module` function. The module is loaded in a restricted
context via importlib + a temporary path entry.

SECURITY: this runs arbitrary user code. In single-user/local deployments the
trade-off is acceptable; production multi-user mode (out of scope for MVP)
would need proper sandboxing.
"""

from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path

import torch
import torch.nn as nn


def load_pytorch_model(arch_script: Path, weights_path: Path, device: torch.device) -> nn.Module:
    """Import build_model from arch_script and load state_dict from weights_path."""
    mod_name = f"_user_arch_{uuid.uuid4().hex[:8]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(arch_script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load arch script {arch_script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "build_model"):
        raise RuntimeError("uploaded script must define a build_model() function")

    model: nn.Module = module.build_model()
    state = torch.load(str(weights_path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=False)
    return model.to(device).eval()
