# Changelog

## 2026-11-30
- Imported the midterm implementation; recorded `pip freeze`.
- Fixed: preview overlays now sample annotated images across the data (test added).
- Fixed: `predict` streams from the split folder (test added).
- Added: `SPLITS` option in `run_all.sh`.
- Fixed: `run_all.sh` is executable.
- Fixed: absolute Ultralytics project directory (test added).
- Fixed: zero-area predictions are dropped at export (test added).
- Added: `data_census.py`, `results/data_census.json`, data notes, experiment log, pilot summaries.
- Added: local demo app (app.py) for images and short videos, with tests.
- Added: severity heuristic, IoU tracker and video processing (exploratory).
- Added: augmentation-off config, experiment runner, result collector and failure-case review tool.
- Added: shared result loader, rebuilt site generator, slide generator and number check.

## 2026-12-01
- Added: yolov8n full-run results in `results/full/` (yolov8s and augmentation-off still pending).
- Fixed: slide requirements include matplotlib (the number check also builds the page); stale next-step
  message in `run_all.sh`; wording of one limitation on the project page.
- Rewritten: README (removed outdated statements; results section pending).

## 2026-12-02
- Added: yolov8s and augmentation-off results; severity cut points refit on yolov8s validation predictions.
- Added: example and failure figures (`results/examples`, `results/failures`), report notes, README results.
- Added: generated project page (`site/`) and slides (`slides/road_damage_cs566.pptx`); `check_numbers.py` passes.
- Changed: `run_app.sh` uses the selected yolov8s model.
