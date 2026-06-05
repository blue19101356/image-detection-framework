"""Snapshot system unit tests."""

import json
import shutil
import tempfile
import time
from pathlib import Path

import pytest

sys_path = str(Path(__file__).resolve().parent.parent)
import sys
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

from src.snapshot import (
    SNAPSHOTS_ROOT,
    _git_hash,
    list_snapshots,
    restore,
    save,
)


@pytest.fixture
def tmp_project(tmp_path):
    model = tmp_path / "best.pt"
    model.write_text("mock model binary")

    config = tmp_path / "config.yaml"
    config.write_text("epochs: 10")

    dataset = tmp_path / "dataset.yaml"
    dataset.write_text("nc: 2\nnames: [cat, dog]")

    return {
        "model": model,
        "config": config,
        "dataset": dataset,
    }


class TestSnapshotSave:
    def test_save_creates_directory(self, tmp_project, monkeypatch):
        monkeypatch.setattr("src.snapshot.SNAPSHOTS_ROOT", Path(tempfile.mkdtemp()))
        try:
            snap_dir = save(
                model_path=tmp_project["model"],
                config_path=tmp_project["config"],
                label="test snapshot",
            )
            assert snap_dir.exists()
            assert (snap_dir / "best.pt").exists()
            assert (snap_dir / "config.yaml").exists()
            assert (snap_dir / "info.json").exists()

            with open(snap_dir / "info.json", "r") as f:
                info = json.load(f)
            assert info["label"] == "test snapshot"
            assert info["model_file"] == "best.pt"
            assert info["git_hash"] is not None
        finally:
            shutil.rmtree(SNAPSHOTS_ROOT, ignore_errors=True)

    def test_save_missing_model_raises(self, tmp_project):
        with pytest.raises(FileNotFoundError):
            save(
                model_path=tmp_project["config"].parent / "nonexistent.pt",
                config_path=tmp_project["config"],
            )

    def test_save_with_metrics(self, tmp_project, monkeypatch):
        monkeypatch.setattr("src.snapshot.SNAPSHOTS_ROOT", Path(tempfile.mkdtemp()))
        try:
            metrics = {"mAP50": 0.85, "mAP50-95": 0.62, "precision": 0.88}
            snap_dir = save(
                model_path=tmp_project["model"],
                config_path=tmp_project["config"],
                dataset_yaml_path=tmp_project["dataset"],
                metrics=metrics,
                label="with metrics",
            )
            with open(snap_dir / "info.json", "r") as f:
                info = json.load(f)
            assert info["metrics"] == metrics
            assert (snap_dir / "dataset.yaml").exists()
        finally:
            shutil.rmtree(SNAPSHOTS_ROOT, ignore_errors=True)


class TestSnapshotList:
    def test_list_empty(self, monkeypatch):
        monkeypatch.setattr("src.snapshot.SNAPSHOTS_ROOT", Path(tempfile.mkdtemp()) / "nonexistent")
        assert list_snapshots() == []

    def test_list_with_snapshots(self, tmp_project, monkeypatch):
        monkeypatch.setattr("src.snapshot.SNAPSHOTS_ROOT", Path(tempfile.mkdtemp()))
        try:
            save(tmp_project["model"], tmp_project["config"], label="first")
            time.sleep(0.1)  # avoid timestamp collision
            save(tmp_project["model"], tmp_project["config"], label="second")
            snaps = list_snapshots()
            assert len(snaps) == 2
            assert snaps[0]["label"] == "second"
        finally:
            shutil.rmtree(SNAPSHOTS_ROOT, ignore_errors=True)


class TestSnapshotRestore:
    def test_restore_copies_model(self, tmp_project, monkeypatch):
        monkeypatch.setattr("src.snapshot.SNAPSHOTS_ROOT", Path(tempfile.mkdtemp()))
        try:
            snap_dir = save(tmp_project["model"], tmp_project["config"], label="restore test")
            snap_id = snap_dir.name

            target = Path(tempfile.mkdtemp()) / "restored.pt"
            result = restore(snap_id, target)
            assert result.exists()
            assert result.read_text() == "mock model binary"
        finally:
            shutil.rmtree(SNAPSHOTS_ROOT, ignore_errors=True)

    def test_restore_nonexistent_snapshot(self):
        with pytest.raises(FileNotFoundError):
            restore("99999999_999999", "output.pt")


class TestGitHash:
    def test_returns_string(self):
        h = _git_hash()
        assert isinstance(h, str)
        assert len(h) > 0