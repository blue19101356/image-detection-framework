"""Config loading and validation module.

Loads YAML config, merges CLI overrides, and validates key fields.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load YAML config file and apply CLI overrides.

    Args:
        config_path: Path to YAML config file.
        overrides: Key-value overrides, e.g. {'training': {'epochs': 200}}.

    Returns:
        Merged config dict.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path.resolve()}")

    with open(path, "r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    if overrides:
        config = _deep_merge(config, overrides)

    config = _resolve_env_vars(config)
    return config


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate config completeness. Returns list of warnings (empty = OK).

    Does not block training, only issues warnings.
    """
    warnings: list[str] = []

    if not config.get("data", {}).get("classes"):
        warnings.append("data.classes is empty - please fill in class names")

    data_path = config.get("data", {}).get("path", "")
    if data_path and not Path(data_path).exists():
        warnings.append(f"Dataset config file not found: {data_path}")

    batch = config.get("training", {}).get("batch", 16)
    if batch <= 0:
        warnings.append(f"training.batch is invalid: {batch}")

    epochs = config.get("training", {}).get("epochs", 100)
    if epochs <= 0:
        warnings.append(f"training.epochs is invalid: {epochs}")

    return warnings


def build_ultralytics_args(config: dict[str, Any]) -> dict[str, Any]:
    """Convert internal config to ultralytics-compatible argument dict."""
    t = config.get("training", {})
    a = config.get("augmentation", {})
    c = config.get("checkpoint", {})

    return {
        "data": config.get("data", {}).get("path", ""),
        "epochs": t.get("epochs", 100),
        "batch": t.get("batch", 16),
        "imgsz": t.get("imgsz", 640),
        "lr0": t.get("lr0", 0.001),
        "lrf": t.get("lrf", 0.01),
        "momentum": t.get("momentum", 0.937),
        "weight_decay": t.get("weight_decay", 0.0005),
        "warmup_epochs": t.get("warmup_epochs", 3),
        "warmup_momentum": t.get("warmup_momentum", 0.8),
        "patience": t.get("patience", 50),
        "workers": t.get("workers", 4),
        "device": t.get("device", 0),
        "seed": t.get("seed", 42),
        "hsv_h": a.get("hsv_h", 0.015),
        "hsv_s": a.get("hsv_s", 0.7),
        "hsv_v": a.get("hsv_v", 0.4),
        "degrees": a.get("degrees", 0.0),
        "translate": a.get("translate", 0.1),
        "scale": a.get("scale", 0.5),
        "shear": a.get("shear", 0.0),
        "perspective": a.get("perspective", 0.0),
        "flipud": a.get("flipud", 0.0),
        "fliplr": a.get("fliplr", 0.5),
        "mosaic": a.get("mosaic", 1.0),
        "mixup": a.get("mixup", 0.0),
        "save_period": c.get("save_period", 10),
        "save": c.get("save_best", True),
        "project": c.get("output_dir", "outputs/runs"),
        "exist_ok": True,
    }


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge dicts, override values take priority."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _resolve_env_vars(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve environment variable references ${VAR_NAME} in config."""
    result = {}
    for key, value in config.items():
        if isinstance(value, dict):
            result[key] = _resolve_env_vars(value)
        elif isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            var_name = value[2:-1]
            result[key] = os.environ.get(var_name, "")
        else:
            result[key] = value
    return result