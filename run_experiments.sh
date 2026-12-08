#!/usr/bin/env bash
# The exact experiment set we report (about 2800 images per country). Usage: ./run_experiments.sh /path/to/RDD2022 [mps|0|cpu]
# Baselines yolov8n and yolov8s on val+test; augmentation-off yolov8n on val only. Activate the venv first.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; RDD="${1:?path to extracted RDD2022 folder}"; OUT="${OUT:-$ROOT/experiment/full}"
DEVICE="${2:-mps}"; RDD="$(cd "$RDD" && pwd)"
cd "$(dirname "$0")"
echo "START $(date)"
OUT="$OUT" PER_COUNTRY=2800 EPOCHS=30 MODELS="yolov8n yolov8s" SPLITS="val test" ./run_all.sh "$RDD" "$DEVICE"
echo "AUGOFF START $(date)"
M="$OUT/yolov8n_noaug"; D="$OUT/prepared/data.yaml"
python model.py train --data "$D" --weights yolov8n.pt --config train_noaug.yaml --device "$DEVICE" --epochs 30 --output "$M" --name train
python model.py val --data "$D" --weights "$M/train/weights/best.pt" --config train_noaug.yaml --split val --device "$DEVICE" --output "$M"
python model.py predict --data "$D" --weights "$M/train/weights/best.pt" --config train_noaug.yaml --split val --device "$DEVICE" --output "$M"
python analyze.py --prepared "$OUT/prepared" --predictions "$M/predictions_val.json" --split val --ultralytics-metrics "$M/metrics_val.json" --out "$M/analysis_val"
echo "ALL DONE $(date)"
