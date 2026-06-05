"""Trainer unit tests: config loading, validation, dataset checks."""

import sys
from pathlib import Path

sys_path = str(Path(__file__).resolve().parent.parent)
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

import tempfile

import pytest
import yaml


class TestConfigLoading:
    def test_load_valid_config(self):
        from src.config import load_config
        config_path = Path(sys_path) / "configs" / "default.yaml"
        config = load_config(config_path)
        assert "model" in config
        assert "training" in config
        assert "augmentation" in config
        assert config["training"]["epochs"] == 100

    def test_load_missing_file_raises(self):
        from src.config import load_config
        with pytest.raises(FileNotFoundError):
            load_config("nonexistent.yaml")

    def test_override_merges_deep(self):
        from src.config import load_config
        config_path = Path(sys_path) / "configs" / "default.yaml"
        config = load_config(config_path, {"training": {"epochs": 999}})
        assert config["training"]["epochs"] == 999
        assert config["training"]["batch"] == 16


class TestConfigValidation:
    def test_empty_classes_warns(self):
        from src.config import validate_config
        warnings = validate_config({"data": {"classes": []}, "training": {}})
        assert any("classes" in w for w in warnings)

    def test_valid_config_no_warnings(self):
        from src.config import validate_config
        warnings = validate_config({
            "data": {"classes": ["car", "person"], "path": "data/datasets/custom/dataset.yaml"},
            "training": {"epochs": 50, "batch": 8},
        })
        assert all("batch" not in w for w in warnings)
        assert all("epochs" not in w for w in warnings)

    def test_invalid_batch_warns(self):
        from src.config import validate_config
        warnings = validate_config({"data": {"classes": ["car"]}, "training": {"batch": -1, "epochs": 50}})
        assert any("batch" in w for w in warnings)


class TestBuildUltralyticsArgs:
    def test_returns_expected_keys(self):
        from src.config import build_ultralytics_args, load_config
        config_path = Path(sys_path) / "configs" / "default.yaml"
        config = load_config(config_path)
        args = build_ultralytics_args(config)
        required = ["data", "epochs", "batch", "imgsz", "lr0", "device"]
        for key in required:
            assert key in args, f"Missing param: {key}"


class TestValidateDataset:
    def test_missing_yaml(self):
        from src.trainer import validate_dataset
        issues = validate_dataset("nonexistent.yaml", [])
        assert len(issues) > 0

    def test_valid_yaml_structure(self, tmp_path):
        from src.trainer import validate_dataset

        data_dir = tmp_path / "custom"
        for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
            (data_dir / sub).mkdir(parents=True)

        ds_yaml = data_dir / "dataset.yaml"
        ds_yaml.write_text("nc: 2\nnames: [cat, dog]\npath: .\ntrain: images/train\nval: images/val\n")

        issues = validate_dataset(str(ds_yaml), ["cat", "dog"])
        print(f"Issues: {issues}")