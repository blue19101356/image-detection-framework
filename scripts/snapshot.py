"""Snapshot management CLI.

Usage:
    python scripts/snapshot.py list
    python scripts/snapshot.py save --model best.pt --config configs/default.yaml --label "experiment 1"
    python scripts/snapshot.py restore --id 20250604_215000 --output models/restored.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.snapshot import list_snapshots, restore, save


def cmd_list():
    snapshots = list_snapshots()
    if not snapshots:
        print("No snapshots found.")
        return

    print(f"{'ID':<26} {'Label':<16} {'Model':<20} {'Timestamp':<26} {'Git'}")
    print("-" * 110)
    for s in snapshots:
        sid = s.get("snapshot_id", "?")
        label = s.get("label", "-")
        model = s.get("model_file", "-")
        ts = s.get("timestamp", "-")
        git = s.get("git_hash", "-")
        print(f"{sid:<26} {label:<16} {model:<20} {ts:<26} {git}")


def cmd_save(args):
    snap_dir = save(
        model_path=args.model,
        config_path=args.config,
        dataset_yaml_path=args.dataset,
        label=args.label,
    )
    print(f"Snapshot created: {snap_dir}")


def cmd_restore(args):
    target = restore(args.id, args.output)
    print(f"Model restored to: {target}")


def main():
    parser = argparse.ArgumentParser(description="Snapshot Management System")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all snapshots")

    p_save = sub.add_parser("save", help="Create a snapshot")
    p_save.add_argument("--model", "-m", required=True, help="Model .pt file path")
    p_save.add_argument("--config", "-c", required=True, help="Training config file")
    p_save.add_argument("--dataset", "-d", help="Dataset YAML file")
    p_save.add_argument("--label", "-l", default="", help="Snapshot label")

    p_restore = sub.add_parser("restore", help="Restore a snapshot")
    p_restore.add_argument("--id", required=True, help="Snapshot ID (timestamp)")
    p_restore.add_argument("--output", "-o", required=True, help="Output path for restored model")

    args = parser.parse_args()

    if args.command == "list":
        cmd_list()
    elif args.command == "save":
        cmd_save(args)
    elif args.command == "restore":
        cmd_restore(args)


if __name__ == "__main__":
    main()