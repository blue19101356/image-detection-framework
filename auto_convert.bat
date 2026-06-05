@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================
echo   Labelme JSON -> YOLO Auto Convert
echo ====================================
echo.
.venv\Scripts\python.exe scripts/labelme2yolo.py --json_dir data/datasets/custom/labels/train/ --image_dir data/datasets/custom/images/train/ --output_dir data/datasets/custom/labels/train/ --val_image_dir data/datasets/custom/images/val/ --val_label_dir data/datasets/custom/labels/val/ --delete_json
echo.
echo Done. Start training with:
echo   .venv\Scripts\python.exe scripts\train.py
pause