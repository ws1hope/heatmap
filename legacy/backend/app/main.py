"""FastAPI entry point for Grad-CAM Studio."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import storage
from .api import cam, images, methods, models

app = FastAPI(title="Grad-CAM Studio", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # local single-user deployment
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file mount — serves uploaded images and rendered CAM PNGs.
app.mount("/static", StaticFiles(directory=str(storage.root())), name="static")

app.include_router(methods.router, prefix="/api")
app.include_router(models.router, prefix="/api")
app.include_router(images.router, prefix="/api")
app.include_router(cam.router, prefix="/api")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}
