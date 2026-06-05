"""Inference engine: loads model, runs object detection, returns structured results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from ultralytics import YOLO


def _tensor_to_native(obj: Any) -> Any:
    """Recursively convert PyTorch tensor / numpy types to Python native for JSON."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    if isinstance(obj, np.ndarray):
        return obj.item() if obj.size == 1 else obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _tensor_to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_tensor_to_native(v) for v in obj]
    return obj


class Detector:
    """Object detection inference wrapper.

    Usage:
        detector = Detector("path/to/best.pt")
        results = detector.detect("cat.jpg")
        # => [{"class": "cat", "confidence": 0.92, "bbox": [100, 50, 300, 400]}]
    """

    def __init__(self, model_path: str | Path, device: str = "auto"):
        """
        Args:
            model_path: Path to YOLO weights (.pt).
            device: 'auto' for auto-select GPU/CPU, 'cpu' to force CPU, '0' for GPU 0.
        """
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.device = self._resolve_device(device)
        self.model = YOLO(str(self.model_path))

    def _resolve_device(self, device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def detect(self, image: str | Path | np.ndarray | Image.Image) -> list[dict[str, Any]]:
        """Run object detection on a single image.

        Args:
            image: Image path, numpy array, or PIL Image.

        Returns:
            Detection results:
            [
                {
                    "class": "person",
                    "class_id": 0,
                    "confidence": 0.95,
                    "bbox": [x1, y1, x2, y2]
                },
                ...
            ]
        """
        results = self.model(image, device=self.device, verbose=False)

        detections: list[dict[str, Any]] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls.item())
                cls_name = result.names.get(cls_id, f"class_{cls_id}") if result.names else f"class_{cls_id}"
                bbox = box.xyxy[0].tolist()
                confidence = float(box.conf.item())
                detections.append({
                    "class": cls_name,
                    "class_id": cls_id,
                    "confidence": round(confidence, 4),
                    "bbox": [round(v, 1) for v in bbox],
                })
        return detections

    def detect_batch(self, images: list[str | Path | np.ndarray]) -> list[list[dict[str, Any]]]:
        """Batch detection, returns list of detection lists per image."""
        return [self.detect(img) for img in images]

    def draw(self, image: str | Path | np.ndarray, output_path: str | Path | None = None) -> np.ndarray:
        """Draw detection boxes on image, return annotated numpy array."""
        results = self.model(image, device=self.device, verbose=False)
        annotated = results[0].plot()
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(annotated).save(output_path)
        return annotated

    @property
    def class_names(self) -> dict[int, str]:
        """Return {class_id: class_name} mapping."""
        return self.model.names if self.model.names else {}