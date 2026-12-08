#!/usr/bin/env bash
# End-to-end reproduction on REAL RDD2022 data. Usage:
#   ./run_all.sh /path/to/RDD2022 mps        # Apple Silicon
#   ./run_all.sh /path/to/RDD2022 0          # NVIDIA GPU / Colab
# Optional env: COUNTRIES="Japan India Czech Norway United_States"  PER_COUNTRY=1500  EPOCHS=30  MODELS="yolov8n yolov8s"  SPLITS="val test" (use SPLITS=val for pilots so test stays untouched)
set -euo pipefail
RDD="${1:?path to extracted RDD2022 folder}"; DEVICE="${2:-cpu}"
COUNTRIES="${COUNTRIES:-Japan India Czech Norway United_States}"; PER_COUNTRY="${PER_COUNTRY:-1500}"
EPOCHS="${EPOCHS:-30}"; MODELS="${MODELS:-yolov8n yolov8s}"; OUT="${OUT:-experiment}"; SPLITS="${SPLITS:-val test}"
mkdir -p "$OUT"; pip freeze > "$OUT/pip_freeze.txt"
python rdd2022_manifest.py "$RDD" "$OUT/manifest.csv" --countries $COUNTRIES --per-country "$PER_COUNTRY" | tee "$OUT/manifest_report.json"
python pipeline.py prepare "$OUT/manifest.csv" "$OUT/prepared" --origin zero --clip-tol 2 --seed 42 | tee "$OUT/prepare_audit.json"
for M in $MODELS; do
  python model.py train --data "$OUT/prepared/data.yaml" --weights $M.pt --device "$DEVICE" --epochs "$EPOCHS" --output "$OUT/$M" --name train
  W="$OUT/$M/train/weights/best.pt"
  for S in $SPLITS; do
    python model.py val --data "$OUT/prepared/data.yaml" --weights "$W" --split $S --device "$DEVICE" --output "$OUT/$M"
    python model.py predict --data "$OUT/prepared/data.yaml" --weights "$W" --split $S --device "$DEVICE" --output "$OUT/$M"
    python analyze.py --prepared "$OUT/prepared" --predictions "$OUT/$M/predictions_$S.json" --split $S \
      --ultralytics-metrics "$OUT/$M/metrics_$S.json" --out "$OUT/$M/analysis_$S"
  done
done
echo "Done. Next:  python collect_results.py --experiment $OUT --out results/full && python build_site.py --results results --out site"
