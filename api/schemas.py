"""API request/response data models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class DetectionResult(BaseModel):
    """Single detection result."""
    class_name: str = Field(alias="class")
    class_id: int
    confidence: float
    bbox: list[float]  # [x1, y1, x2, y2]


class DetectResponse(BaseModel):
    """Detection endpoint response."""
    success: bool
    detections: list[DetectionResult] = []
    count: int = 0
    image_size: tuple[int, int] | None = None
    error: str | None = None


class SnapshotInfo(BaseModel):
    """Snapshot summary."""
    snapshot_id: str
    label: str
    timestamp: str
    git_hash: str
    model_file: str
    metrics: dict = {}


class SnapshotListResponse(BaseModel):
    """Snapshot list response."""
    snapshots: list[SnapshotInfo]
    total: int


class SnapshotRestoreResponse(BaseModel):
    """Snapshot restore response."""
    success: bool
    restored_to: str
    error: str | None = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    device: str
    class_count: int
    class_names: dict[int, str]