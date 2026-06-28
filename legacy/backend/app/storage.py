"""Local file storage rooted at $HEATMAP_DATA_DIR (default: ~/.cache/heatmap).

Three buckets: images/, models/, results/. Everything is stored on disk and
served back through FastAPI's StaticFiles mount at /static/<bucket>/<id>.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Literal

Bucket = Literal["images", "models", "results"]

_DATA_ROOT = Path(os.environ.get("HEATMAP_DATA_DIR", Path.home() / ".cache" / "heatmap"))


def root() -> Path:
    _DATA_ROOT.mkdir(parents=True, exist_ok=True)
    for b in ("images", "models", "results"):
        (_DATA_ROOT / b).mkdir(exist_ok=True)
    return _DATA_ROOT


def new_id() -> str:
    return uuid.uuid4().hex[:16]


def bucket_dir(b: Bucket) -> Path:
    return root() / b


def path_for(b: Bucket, name: str) -> Path:
    return bucket_dir(b) / name


def public_url(b: Bucket, name: str) -> str:
    """URL the frontend can GET (served by StaticFiles)."""
    return f"/static/{b}/{name}"
