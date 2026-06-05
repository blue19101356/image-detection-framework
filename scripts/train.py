"""Training entry point.

Usage:
    python scripts/train.py
    python scripts/train.py --config configs/my_config.yaml
    python scripts/train.py --epochs 200 --batch 8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Object Detection Training")
    parser.add_argument(
        "--config", "-c",
        default="configs/default.yaml",
        help="Training config file path (default: configs/default.yaml)",
    )
    parser.add_argument("--epochs", type=int, help="Override training epochs")
    parser.add_argument("--batch", type=int, help="Override batch size")
    parser.add_argument("--lr", type=float, dest="lr0", help="Override learning rate")
    parser.add_argument("--device", default=None, help="Device: 0 or cpu")
    parser.add_argument("--no-snapshot", action="store_true", help="Skip auto-snapshot")
    parser.add_argument("--dry-run", action="store_true", help="Validate only, no training")

    args = parser.parse_args()
    config_path = Path(args.config)

    trainer = Trainer(config_path)

    if args.epochs is not None:
        trainer.config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch is not None:
        trainer.config.setdefault("training", {})["batch"] = args.batch
    if args.lr0 is not None:
        trainer.config.setdefault("training", {})["lr0"] = args.lr0
    if args.device is not None:
        trainer.config.setdefault("training", {})["device"] = int(args.device) if args.device.isdigit() else args.device
    if args.no_snapshot:
        trainer.config.setdefault("snapshot", {})["auto_save"] = False

    issues = trainer.validate()
    if issues:
        print("\n  Validation warnings:")
        for i in issues:
            print(f"  - {i}")
        print()

    if args.dry_run:
        print("Dry run complete (--dry-run). Training not started.")
        return

    print("\nStarting training...\n")
    metrics = trainer.train()
    print(f"\nFinal metrics: {metrics}")


if __name__ == "__main__":
    main()