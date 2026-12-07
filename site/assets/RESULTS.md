# Results

Every number here is read from files in `results/full/` (copies of `experiment/full/`, made by
`collect_results.py`). `check_numbers.py` checks this file against them.

## Setup

* Hardware: Apple M5 Pro laptop, PyTorch device `mps`. Python 3.12.5, Ultralytics 8.4.224, PyTorch 2.15.0
  (full list: `results/full/pip_freeze.txt`).
* Data: RDD2022 labeled train release, five countries (Japan, India, Czech, Norway, United_States), about 2,800
  images requested per country. 14,026 selected, 14,025 accepted (1 byte-identical duplicate rejected).
  Split by group, seed 42: train 9810, validation 2104, test 2111 images.
  Target boxes (all splits): D00 9619, D10 4068, D20 3166, D40 2274. Labels outside the four classes are ignored.
* Training: COCO-pretrained YOLOv8, up to 30 epochs, early-stopping patience 10, image size 640, batch 8, seed 42.
  **One training run per configuration (single seed).** Not bit-for-bit reproducible on Apple GPUs.
* Evaluation: Ultralytics mAP@0.5 and mAP@0.5:0.95; our own one-to-one matcher at confidence 0.25 and IoU 0.5
  for precision, recall, F1, false-positive causes and recall by box size.

## Commands

```bash
./run_experiments.sh /path/to/RDD2022 mps          # trains and scores all three runs
python collect_results.py --experiment experiment/full --out results/full
python severity.py --predictions experiment/full/yolov8s/predictions_val.json \
    --images experiment/full/prepared/images/val --out results/severity/thresholds.json
```

## Model selection

yolov8s was selected because it has the higher **validation** mAP@0.5:0.95. As planned before training, both
baseline models were scored on the test split once each; no choice was made from test scores. The
augmentation-off run was scored on validation only.

## Main table

| Model | Split | mAP@.5 | mAP@.5:.95 | P @0.25 | R @0.25 | F1 @0.25 | Epochs run / best |
|---|---|---|---|---|---|---|---|
| yolov8n | val | 0.386 | 0.182 | 0.605 | 0.340 | 0.435 | 30 / 30 |
| yolov8n | test | 0.416 | 0.197 | 0.627 | 0.402 | 0.490 | 30 / 30 |
| yolov8n, augmentation off | val | 0.280 | 0.119 | 0.513 | 0.267 | 0.351 | 20 / 10 |
| yolov8s (selected) | val | 0.408 | 0.194 | 0.581 | 0.392 | 0.468 | 30 / 30 |
| yolov8s (selected) | test | 0.435 | 0.213 | 0.615 | 0.438 | 0.512 | 30 / 30 |

Per-class mAP@.5:.95, yolov8s, test: D00 0.270, D10 0.214, D20 0.259, D40 (pothole) 0.108.

## What the error analysis shows (yolov8s, test, confidence 0.25)

* Found 1309 of 2989 labeled boxes; 818 false positives: 378 background, 377 localization, 53 wrong class,
  10 duplicate.
* Recall by box size: small 0.218, medium 0.484, large 0.601.
* Recall by country: United States 0.67, Japan 0.42, Czech 0.26, India 0.23, Norway 0.19.
* Pothole recall 0.234, the lowest of the four classes.
* Wrong-class confusions are rare (see the confusion matrix in `yolov8s/analysis_test/analysis.png`); most errors are
  misses.

## Limitations

* Our test split is held out from the labeled training release, **not** the official RDD2022/CRDDC test set, so
  scores are not comparable with the challenge leaderboard.
* RDD2022 has no sequence IDs; groups are blocks of 25 consecutive file numbers, a **proxy**. Similar frames may
  cross splits, which would inflate scores.
* Single seed per configuration; both baselines were still improving at epoch 30.
* The augmentation-off run stopped early, so that comparison also differs in epochs run.
* Severity levels and video tracking are **unvalidated course-demo heuristics** (no severity labels, no tracking
  ground truth).
