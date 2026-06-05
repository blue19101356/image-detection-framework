"""Convert labelme JSON annotations to YOLO format.

Usage:
    python scripts/labelme2yolo.py --json_dir data/datasets/custom/labels/train/ --image_dir data/datasets/custom/images/train/ --output_dir data/datasets/custom/labels/train/
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def convert_one(json_path, image_dir, output_dir, class_map):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    img_w, img_h = data["imageWidth"], data["imageHeight"]
    lines = []
    for s in data.get("shapes", []):
        label = s["label"]
        points = s["points"]
        if len(points) < 2:
            continue
        if label not in class_map:
            class_map[label] = len(class_map)
        cid = class_map[label]
        x1, y1 = points[0]
        x2, y2 = points[1]
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        w = abs(x2 - x1) / img_w
        h = abs(y2 - y1) / img_h
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{json_path.stem}.txt").write_text("\n".join(lines), encoding="utf-8")
    return len(lines)


def find_image(json_path, image_dir):
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".PNG", ".JPG", ".JPEG", ".BMP"]:
        p = image_dir / (json_path.stem + ext)
        if p.exists():
            return p
    return None


def update_yaml(path, updates):
    if not path.exists():
        return
    content = path.read_text(encoding="utf-8")
    for pattern, repl in updates.items():
        content = re.sub(pattern, repl, content, flags=re.MULTILINE)
    path.write_text(content, encoding="utf-8")
    print(f"  Updated: {path}")


def main():
    p = argparse.ArgumentParser(description="Convert labelme JSON to YOLO format")
    p.add_argument("--json_dir", required=True)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--val_image_dir", default=None)
    p.add_argument("--val_label_dir", default=None)
    p.add_argument("--delete_json", action="store_true")
    args = p.parse_args()

    json_dir = Path(args.json_dir)
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    jsons = sorted(json_dir.glob("*.json"))

    if not jsons:
        print("No JSON files found.")
        return

    class_map = {}
    split_idx = max(len(jsons) - int(len(jsons) * args.val_ratio), 0)
    total_boxes = 0
    train_n, val_n = 0, 0

    for i, jf in enumerate(jsons):
        is_val = i >= split_idx
        lbl_out = Path(args.val_label_dir) if (is_val and args.val_label_dir) else output_dir
        boxes = convert_one(jf, image_dir, lbl_out, class_map)
        total_boxes += boxes

        img = find_image(jf, image_dir)
        if img and is_val and args.val_image_dir:
            dst = Path(args.val_image_dir) / img.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(img), str(dst))
            val_n += 1
        else:
            train_n += 1

        if args.delete_json:
            jf.unlink()
        print(f"  [{i+1}/{len(jsons)}] {jf.name} -> {boxes} box(es) -> {'val' if is_val else 'train'}")

    names = list(class_map.keys())
    print(f"\nDone. {len(jsons)} files, {total_boxes} boxes. Train: {train_n}, Val: {val_n}")
    print(f"Classes: {names}")

    # Auto-update config files
    update_yaml(ROOT / "data/datasets/custom/dataset.yaml", {
        r"^nc:\s*\d+": f"nc: {len(names)}",
        r"^names:\s*\[.*\]": f"names: {names}",
    })
    update_yaml(ROOT / "configs/default.yaml", {
        r"classes:\s*\[.*\]": f"classes: {names}",
    })


if __name__ == "__main__":
    main()