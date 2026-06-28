"""POST /api/images — upload an image, return id + URL + dimensions."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from .. import storage
from ..schemas import ImageInfo

router = APIRouter(tags=["images"])

ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@router.post("/images", response_model=ImageInfo)
async def upload_image(file: UploadFile = File(...)) -> ImageInfo:
    if not file.filename:
        raise HTTPException(status_code=400, detail="missing filename")
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=400, detail=f"unsupported extension {ext}")

    image_id = storage.new_id()
    out_name = f"{image_id}{ext}"
    out_path = storage.path_for("images", out_name)
    out_path.write_bytes(await file.read())

    with Image.open(out_path) as img:
        width, height = img.size

    return ImageInfo(
        id=out_name,            # we use filename-with-ext as the canonical id
        url=storage.public_url("images", out_name),
        width=width,
        height=height,
    )
