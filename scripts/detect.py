"""Inference entry point.

Usage:
    python scripts/detect.py --model best.pt --image cat.jpg
    python scripts/detect.py --model best.pt --image cat.jpg --draw --output result.jpg
    python scripts/detect.py --model best.pt --dir ./test_images/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detector import Detector


def main():
    parser = argparse.ArgumentParser(description="YOLO Object Detection Inference")
    parser.add_argument("--model", "-m", required=True, help="Model weights path (.pt)")
    parser.add_argument("--image", "-i", help="Single image path")
    parser.add_argument("--dir", "-d", help="Batch detection directory")
    parser.add_argument("--device", default="auto", help="Inference device (auto/cpu/0)")
    parser.add_argument("--draw", action="store_true", help="Draw detection boxes")
    parser.add_argument("--output", "-o", default=None, help="Annotated image output path")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")

    args = parser.parse_args()

    if not args.image and not args.dir:
        parser.error("Must specify --image or --dir")

    detector = Detector(args.model, device=args.device)
    print(f"Model loaded, device: {detector.device}")
    print(f"Classes: {detector.class_names}")

    if args.image:
        results = detector.detect(args.image)
        _print_results(results, args.json, detector.class_names)

        if args.draw:
            output_path = args.output or f"{Path(args.image).stem}_detected.jpg"
            detector.draw(args.image, output_path)
            print(f"Annotated image saved: {output_path}")

    elif args.dir:
        img_dir = Path(args.dir)
        image_files = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg"))
        for img_path in sorted(image_files):
            results = detector.detect(img_path)
            print(f"\n--- {img_path.name} ---")
            _print_results(results, args.json, detector.class_names)


def _print_results(results, as_json, class_names=None):
    if as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        if not results:
            print("  No objects detected")
        for r in results:
            print(f"  {r['class']}: {r['confidence']} @ {r['bbox']}")


if __name__ == "__main__":
    main()