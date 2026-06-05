"""Detector unit tests (without real model loading)."""

import sys
from pathlib import Path

sys_path = str(Path(__file__).resolve().parent.parent)
if sys_path not in sys.path:
    sys.path.insert(0, sys_path)

import pytest


class TestDetectorInit:
    def test_missing_model_raises(self):
        from src.detector import Detector
        with pytest.raises(FileNotFoundError):
            Detector("nonexistent_model.pt")


class TestTensorToNative:
    def test_converts_basic_types(self):
        from src.detector import _tensor_to_native

        assert _tensor_to_native(42) == 42
        assert _tensor_to_native(3.14) == 3.14
        assert _tensor_to_native("hello") == "hello"
        assert _tensor_to_native([1, 2, 3]) == [1, 2, 3]
        assert _tensor_to_native({"a": 1}) == {"a": 1}

    def test_converts_nested(self):
        from src.detector import _tensor_to_native

        nested = {"a": [1, 2], "b": {"c": 3}}
        assert _tensor_to_native(nested) == nested