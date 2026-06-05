"""API route definitions."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from src.detector import Detector
from src.snapshot import list_snapshots, restore, save

from .schemas import (
    DetectResponse,
    DetectionResult,
    HealthResponse,
    SnapshotInfo,
    SnapshotListResponse,
    SnapshotRestoreResponse,
)

router = APIRouter()

detector: Detector | None = None

CONFIG_PATH = Path("configs/default.yaml")


def set_detector(det: Detector) -> None:
    global detector
    detector = det


@router.post("/detect", response_model=DetectResponse)
async def detect(file: UploadFile = File(...)):
    """Upload an image for object detection."""
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        results = detector.detect(image)
        detections = [
            DetectionResult(
                class_name=r["class"],
                class_id=r["class_id"],
                confidence=r["confidence"],
                bbox=r["bbox"],
            )
            for r in results
        ]

        return DetectResponse(
            success=True,
            detections=detections,
            count=len(detections),
            image_size=image.size,
        )
    except Exception as e:
        return DetectResponse(success=False, error=str(e))


@router.get("/health", response_model=HealthResponse)
async def health():
    """Service health check."""
    if detector is None:
        return HealthResponse(
            status="no_model",
            model_loaded=False,
            device="N/A",
            class_count=0,
            class_names={},
        )
    return HealthResponse(
        status="ok",
        model_loaded=True,
        device=detector.device,
        class_count=len(detector.class_names),
        class_names=detector.class_names,
    )


@router.get("/snapshots", response_model=SnapshotListResponse)
async def get_snapshots():
    """List all snapshots."""
    snaps = list_snapshots()
    return SnapshotListResponse(
        snapshots=[SnapshotInfo(**s) for s in snaps],
        total=len(snaps),
    )


@router.post("/snapshots")
async def create_snapshot(model_path: str, label: str = ""):
    """Manually create a snapshot."""
    try:
        snap_dir = save(
            model_path=model_path,
            config_path=CONFIG_PATH,
            label=label,
        )
        return {"success": True, "snapshot_path": str(snap_dir)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/snapshots/{snapshot_id}/restore", response_model=SnapshotRestoreResponse)
async def restore_snapshot(snapshot_id: str, target_path: str = "outputs/exports/restored.pt"):
    """Restore model from a snapshot."""
    try:
        output = restore(snapshot_id, target_path)
        return SnapshotRestoreResponse(success=True, restored_to=str(output))
    except Exception as e:
        return SnapshotRestoreResponse(success=False, restored_to="", error=str(e))