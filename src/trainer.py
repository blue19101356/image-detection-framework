"""Training manager: wraps ultralytics YOLO with config-driven training + snapshot integration.

Provides both Python API and CLI entry points, designed for AutoML extension.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from ultralytics import YOLO

from .config import build_ultralytics_args, load_config, validate_config
from .snapshot import save as save_snapshot


def validate_dataset(dataset_yaml_path: str | Path, classes: list[str]) -> list[str]:
    """Validate dataset integrity. Returns list of issues.

    Checks:
    - dataset.yaml exists and is well-formed
    - Label files exist in labels/ directory
    - Class names match
    """
    import yaml

    issues: list[str] = []
    ds_path = Path(dataset_yaml_path)

    if not ds_path.exists():
        issues.append(f"Dataset config file missing: {ds_path}")
        return issues

    with open(ds_path, "r", encoding="utf-8") as f:
        ds_config = yaml.safe_load(f)

    ds_classes = ds_config.get("names", [])
    nc = ds_config.get("nc", 0)

    if nc == 0:
        issues.append("dataset.yaml: nc=0, class count not defined")
    if nc != len(ds_classes):
        issues.append(f"dataset.yaml: nc={nc} != len(names)={len(ds_classes)}")

    if classes and set(classes) != set(ds_classes):
        issues.append("config.yaml data.classes does not match dataset.yaml names")

    base_dir = ds_path.parent
    train_img = base_dir / "images" / "train"
    val_img = base_dir / "images" / "val"
    train_lbl = base_dir / "labels" / "train"
    val_lbl = base_dir / "labels" / "val"

    for d in [train_img, val_img, train_lbl, val_lbl]:
        if not d.exists():
            issues.append(f"Dataset directory missing: {d}")

    if train_img.exists() and train_lbl.exists():
        train_images = {f.stem for f in train_img.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}}
        train_labels = {f.stem for f in train_lbl.iterdir() if f.suffix == ".txt"}
        orphan_images = train_images - train_labels
        orphan_labels = train_labels - train_images
        if orphan_images:
            issues.append(f"Train: {len(orphan_images)} images missing labels: {list(orphan_images)[:5]}...")
        if orphan_labels:
            issues.append(f"Train: {len(orphan_labels)} labels missing images: {list(orphan_labels)[:5]}...")

    return issues


class Trainer:
    """Training manager encapsulating the full training workflow.

    Usage:
        trainer = Trainer("configs/default.yaml")
        trainer.train()
    """

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.config = load_config(self.config_path)
        self.model: YOLO | None = None
        self.results: Any = None
        self._metrics: dict[str, Any] = {}

    def validate(self) -> list[str]:
        """Run all pre-training validations."""
        issues = []

        config_issues = validate_config(self.config)
        issues.extend(config_issues)

        data_path = self.config.get("data", {}).get("path", "")
        classes = self.config.get("data", {}).get("classes", [])
        if data_path:
            ds_issues = validate_dataset(data_path, classes)
            issues.extend([f"[Dataset] {i}" for i in ds_issues])

        return issues

    def train(self) -> dict[str, Any]:
        """Start training, auto-save snapshot on completion. Returns metrics dict."""
        model_name = self.config.get("model", {}).get("name", "yolov8n.pt")
        print(f"Loading pretrained model: {model_name}")
        self.model = YOLO(model_name)

        args = build_ultralytics_args(self.config)
        print(f"Training params: classes={self.config['data'].get('classes', [])}")

        self.results = self.model.train(**args)

        if hasattr(self.results, "results_dict"):
            self._metrics = dict(self.results.results_dict)
        elif isinstance(self.results, dict):
            self._metrics = dict(self.results)
        else:
            self._metrics = {"status": "completed"}

        print(f"Training complete. Metrics: {self._metrics}")

        if self.config.get("snapshot", {}).get("auto_save", True):
            best_pt = self._find_best_model()
            if best_pt:
                snap_dir = save_snapshot(
                    model_path=best_pt,
                    config_path=self.config_path,
                    dataset_yaml_path=self.config.get("data", {}).get("path"),
                    metrics=self._metrics,
                    label="auto",
                )
                print(f"Snapshot saved: {snap_dir}")

        return self._metrics

    def _find_best_model(self) -> Path | None:
        """Find best.pt in training outputs."""
        output_dir = Path(self.config.get("checkpoint", {}).get("output_dir", "outputs/runs"))
        if not output_dir.exists():
            return None

        weights_dirs = sorted(
            [d for d in output_dir.iterdir() if d.is_dir() and (d / "weights").exists()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for weights_dir in weights_dirs:
            best = weights_dir / "weights" / "best.pt"
            if best.exists():
                return best
        return None