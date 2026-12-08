#!/usr/bin/env bash
# Start the local demo app with the trained yolov8s model (selected on validation), then open http://127.0.0.1:8000
# Usage: ./run_app.sh [mps|cpu|0]     (needs .venv from requirements-model.txt and experiment/full/yolov8s/train/weights/best.pt)
cd "$(dirname "$0")"
exec .venv/bin/python app.py --weights experiment/full/yolov8s/train/weights/best.pt \
  --thresholds results/severity/thresholds.json --device "${1:-mps}"
