# Experiment log

Machine: Apple M5 Pro (15 CPU cores, 16 GPU cores, 24 GB RAM), macOS (Darwin 25.5.0), device `mps`.
Software: Python 3.12.5, torch 2.15.0, ultralytics 8.4.224 (`evidence/pip_freeze.txt`).

## 2026-11-30

| # | What / command | Runtime | Outcome |
|---|---|---|---|
| 1 | venv, `pip install -r requirements-model.txt`, `python -m unittest discover -s tests -v` | not timed | 16/16 pass |
| 2 | Extract 5 countries from the release zip (Python `zipfile`) | not timed | OK, 34007 labeled images. macOS `unzip` reports the >4 GB archive as corrupt; Python reads it |
| 3 | `rdd2022_manifest.py ... --per-country 100`, `pipeline.py prepare --origin zero --clip-tol 2 --seed 42` | not timed | 500/500 accepted. Preview bug found (fix 1) |
| 4 | `OUT=experiment/pilot PER_COUNTRY=200 EPOCHS=3 MODELS=yolov8n SPLITS=val ./run_all.sh ../RDD2022 mps` | 0 s | FAIL, exit 126: script not executable |
| 5 | same | 87 s | FAIL: Ultralytics saved weights under `runs/detect/...` |
| 6 | same | 74 s | FAIL: zero-area predicted boxes rejected by the evaluator |
| 7 | same | 74 s | PASS: train, val, predict, analyze |
| 8 | `python data_census.py ../RDD2022 results/data_census.json` | not timed | OK |

Pilot uses `SPLITS=val` so that no test split is scored before the full run.

### Pilot result (wiring and timing only, **not** a project result)

3 epochs, 700 training images. Files: `results/pilot_val/`. Validation mAP@0.5 is about 0.06, which only
shows that the chain runs on real data. Epoch wall time was about 18 s (`results.csv`).

### Bugs found on real data (fixes 1, 3, 4 and 5 have regression tests)

1. Preview overlays showed only the first 8 images (all Czech, mostly empty).
2. `run_all.sh` had no executable bit.
3. A list source made Ultralytics load every image into memory as one batch (found by reading the
   library code before the first run).
4. A relative `--output` was relocated by Ultralytics under `runs/detect/`.
5. Zero-area predictions (confidence about 0.001) stopped `analyze.py`.

Also noted: MPS lacks deterministic implementations for some operators, so seed 42 does **not** make
training bit-for-bit reproducible on this device.

## 2026-11-30: timing benchmark

`model.py train --epochs 2 --device mps` on 3000 images (600 per country; 2100 train, 450 val),
`results/benchmark_timing.json`. Ultralytics reported `Using 0 dataloader workers` even with
`workers: 8`, so the two yolov8n runs are effectively repeats (53.2 vs 52.8 s/epoch). yolov8s: 85.7 s/epoch.
These runs are for timing only.

## 2026-11-30 22:26: full run launched (option B)

`nohup caffeinate -is experiment/code_snapshot/full_run.sh <repo>` (code frozen from the commit in
`experiment/code_snapshot/COMMIT`; same steps as `run_experiments.sh`). 2800 images per country requested:
14026 selected, 14025 accepted (1 byte-identical duplicate rejected); 9810 train / 2104 val / 2111 test.
Launched on battery power. Outcome: pending.

Demo app checked in Chrome with the pilot weights on CPU (one image, and a 2 s clip made from that image):
upload, drawing and video playback work. This is a wiring check only.

## 2026-11-30: remotes

GitLab (`origin`) could not be read: no stored credentials (`could not read Username`), so nothing was pushed
there. At the repository owner's request, added the private GitHub repository `Rupak2906/RDD` as remote `github`.

Power: the full run started on battery; the laptop was on AC power by 22:38 and training was still running.

## 2026-11-30 to 12-01: power interruptions during the full run

* On a 30 W adapter the battery discharged while showing "charging" (about 1.6 A out of the battery at one reading).
* The lid was closed for transport and the Mac slept (macOS log shows sleep on battery). The training process
  survived and continued after waking: 15 of 30 epochs of yolov8n were complete at 01:00 on 12-01. Per-epoch wall
  times in `results.csv` therefore include some paused time.
* By 01:02 a 94 W adapter was connected and the battery was charging at about 3.5 A.
* The owner gave standing approval to proceed with routine project steps without asking.

## 2026-12-01: report tooling

Added `report_data.py`, a rewritten `build_site.py`, `make_slides.py` and `check_numbers.py`
(slide dependencies in a separate `.venv-slides`, so the training environment was not changed). Crash-tested on a
scratch copy of the pilot files with validation copied in as "test" (wiring only; nothing kept).

## 2026-12-01: full run, first model finished (yolov8n)

All 30 of 30 epochs ran (early stopping did not trigger); `results.csv` reports 12748.5 s cumulative training
time at epoch 30 (includes some paused time, see above). Scored on val and test: see
`results/full/yolov8n/metrics_{val,test}.json`. yolov8s was still training when these files were collected;
the augmentation-off run had not started. Single seed.

Training curve (yolov8n): the best epoch was the last one (30) and validation mAP was still rising, so the
30-epoch cap probably limited this model. `close_mosaic: 10` turns mosaic augmentation off for the last 10 epochs.

Report preview built from these partial results into a scratch folder (not committed): the page had no
horizontal overflow at 390 px width and its images loaded. Slide layout has not been checked visually yet.

2026-12-01 03:33: at the owner's request the full run was suspended (`SIGSTOP`) during yolov8s epoch 14
(13 epochs complete), to be continued later with `SIGCONT`. The augmentation-off run had not started.
Per-epoch wall times in `results.csv` will include the paused time.

2026-12-01 (afternoon, local time): severity cut points fitted on yolov8n validation predictions (`results/severity/thresholds.json`,
exploratory, no severity labels). Demo app restarted with the final yolov8n weights (`./run_app.sh`). Checked by
uploading 10 random test-split images over HTTP (6 got at least one detection, 4 got none; wiring check, not a
metric) and one image in Chrome. The 300 MB upload limit and bad-file error message also behave.

## 2026-12-02: full run finished
`ALL DONE` at 10:00 (no tracebacks). yolov8n: 30 epochs. yolov8s: 30 epochs (resumed after the pause, see above; the
wall time in its `results.csv` includes about 25 hours of pause, so it is not training time). yolov8n with augmentation
off: stopped early at epoch 20 (best epoch 10, patience 10); its `args.yaml` shows every augmentation set to 0.
Both baselines were scored once on test. The augmentation-off model was scored on validation only.
yolov8s has the higher validation mAP@0.5:0.95, so it is the selected model.
Notes for interpretation (from `per_country.json` and `results.csv`): the test split has 550 United States images
against 279 in validation, and the United States has the highest recall for both models, so test scores are higher
partly because of country mix. The augmentation-off run's training box loss kept falling while its validation box
loss rose (overfitting), and it early-stopped. The two arms differ in epochs run, so this is not a controlled
comparison of epochs. Both baselines had their best epoch at 30.
