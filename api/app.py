"""FastAPI main application entry point.

Start:
    uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
    python -m api.app --model outputs/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import Detector

from .routes import router, set_detector

app = FastAPI(
    title="Image Detection API",
    description="YOLOv8 Object Detection Web API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


def create_app(model_path: str):
    """Initialize app and load model."""
    detector = Detector(model_path)
    set_detector(detector)
    return app


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description="Start Detection API Service")
    parser.add_argument("--model", "-m", default="outputs/best.pt", help="Model weights path")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address")
    parser.add_argument("--port", type=int, default=8000, help="Port number")
    args = parser.parse_args()

    model_path = args.model
    if not Path(model_path).exists():
        print(f"[WARN] Model file not found: {model_path}")
        print("Service will start in 'no_model' state.")

    try:
        detector = Detector(model_path, device="auto")
        set_detector(detector)
        print(f"Model loaded: {model_path}")
        print(f"Device: {detector.device}")
        print(f"Classes: {detector.class_names}")
    except FileNotFoundError:
        print(f"[WARN] Model {model_path} not found, API started but detection unavailable")

    uvicorn.run(app, host=args.host, port=args.port)