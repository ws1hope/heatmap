"""ONNX model loader — supports gradient-free CAM methods only.

We wrap an onnxruntime InferenceSession in a thin torch.nn.Module so that
pytorch-grad-cam's forward-only methods (EigenCAM/ScoreCAM/AblationCAM) can
treat it like any other PyTorch model.

Note: this is forward-only; methods that require backward (.requires_grad in
the method spec) MUST be filtered out at the API layer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class OnnxWrappedModel(nn.Module):
    """Wraps an onnxruntime session in a torch.nn.Module facade.

    Forward returns a torch tensor on CPU. No gradient tape is recorded, so
    only gradient-free CAM methods will work with this.
    """

    def __init__(self, onnx_path: str | Path):
        super().__init__()
        import onnxruntime as ort  # local import — keep cold-start light

        self._session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        # Expose a hookable feature extractor — most gradient-free CAMs need
        # the activation hook, which requires an actual nn.Module subgraph.
        # For ONNX we expose a single passthrough; users selecting EigenCAM
        # should hook on the wrapper itself.
        self.feature_proxy = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature_proxy(x)
        np_input = feat.detach().cpu().numpy().astype(np.float32)
        (np_output,) = self._session.run(None, {self._input_name: np_input})
        return torch.from_numpy(np_output).to(x.device)
