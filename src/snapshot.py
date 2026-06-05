"""Snapshot system: save/restore model weights, config, and code version state.

Snapshot directory structure:
  snapshots/
    20250604_215000/
      best.pt        (trained model weights)
      config.yaml    (training config used)
      dataset.yaml   (dataset config)
      info.json      (metadata: git hash, timestamp, metrics)
"""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


SNAPSHOTS_ROOT = Path("snapshots")


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _git_hash() -> str:
    """Get current Git commit short hash, returns 'unknown' on failure."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=_repo_root(),
        )
        return result.stdout.strip() if result.returncode == 0 else "unknown"
    except (FileNotFoundError, OSError):
        return "unknown"


def save(
    model_path: str | Path,
    config_path: str | Path,
    dataset_yaml_path: str | Path | None = None,
    metrics: dict[str, Any] | None = None,
    label: str = "",
) -> Path:
    """Create a snapshot.

    Args:
        model_path: Path to trained .pt weights.
        config_path: Training config file used.
        dataset_yaml_path: Dataset config, inferred from config by default.
        metrics: Training metrics (mAP, loss, etc.), written to info.json.
        label: Optional custom label.

    Returns:
        Snapshot directory path.
    """
    ts = _timestamp()
    snap_dir = SNAPSHOTS_ROOT / ts
    snap_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(model_path)
    config_path = Path(config_path)

    if model_path.exists():
        shutil.copy2(model_path, snap_dir / model_path.name)
    else:
        raise FileNotFoundError(f"Model file not found: {model_path}")

    shutil.copy2(config_path, snap_dir / config_path.name)

    if dataset_yaml_path:
        ds_path = Path(dataset_yaml_path)
        if ds_path.exists():
            shutil.copy2(ds_path, snap_dir / ds_path.name)

    info: dict[str, Any] = {
        "timestamp": ts,
        "label": label,
        "git_hash": _git_hash(),
        "model_file": model_path.name,
        "config_file": config_path.name,
        "metrics": metrics or {},
    }
    with open(snap_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    return snap_dir


def list_snapshots() -> list[dict[str, Any]]:
    """List all snapshot summaries, newest first."""
    if not SNAPSHOTS_ROOT.exists():
        return []

    result: list[dict[str, Any]] = []
    for snap_dir in sorted(SNAPSHOTS_ROOT.iterdir(), reverse=True):
        if not snap_dir.is_dir():
            continue
        info_file = snap_dir / "info.json"
        if info_file.exists():
            with open(info_file, "r", encoding="utf-8") as f:
                info = json.load(f)
            info["snapshot_id"] = snap_dir.name
            result.append(info)
    return result


def restore(snapshot_id: str, target_model_path: str | Path) -> Path:
    """Restore model weights from a snapshot.

    Args:
        snapshot_id: Snapshot directory name (timestamp format).
        target_model_path: Destination path for restored model.

    Returns:
        Path to restored model file.
    """
    snap_dir = SNAPSHOTS_ROOT / snapshot_id
    if not snap_dir.exists():
        raise FileNotFoundError(f"Snapshot not found: {snap_dir}")

    info_file = snap_dir / "info.json"
    if not info_file.exists():
        raise FileNotFoundError(f"Snapshot metadata missing: {info_file}")

    with open(info_file, "r", encoding="utf-8") as f:
        info = json.load(f)

    model_name = info.get("model_file", "best.pt")
    source_model = snap_dir / model_name
    if not source_model.exists():
        raise FileNotFoundError(f"Model file missing in snapshot: {source_model}")

    target = Path(target_model_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_model, target)
    return target
