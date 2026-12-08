# Road damage detection on RDD2022

CS 566 (UW–Madison, Computer Vision) group project: Rupak Sharma, Heet Joshi, Devansh Mittal.

We fine-tune COCO-pretrained YOLOv8 detectors to find four kinds of road damage: longitudinal cracks (D00),
transverse cracks (D10), alligator cracks (D20) and potholes (D40). The repository covers data preparation,
training, evaluation, error analysis, a local demo app, and the generators for the project page and slides.

## Results

Everything below comes from the files in `results/full/` (one training run per configuration, seed 42, 14,025
images from five countries: 9,810 train, 2,104 validation, 2,111 test). Our test split is a held-out part of the
labeled release, not the official challenge test set.

| Model | Val mAP@.5 | Val mAP@.5:.95 | Test mAP@.5 | Test mAP@.5:.95 | Test P @0.25 | Test R @0.25 |
|---|---|---|---|---|---|---|
| yolov8n | 0.386 | 0.182 | 0.416 | 0.197 | 0.627 | 0.402 |
| yolov8s (selected on validation) | 0.408 | 0.194 | 0.435 | 0.213 | 0.615 | 0.438 |

* At confidence 0.25, yolov8s found 1309 of 2989 labeled test boxes; more than half of the labeled damage is missed.
* Potholes are the weakest class; recall rises with box size; recall is far lower for Norway (0.19) than for the United States (0.67).
* With augmentation off, yolov8n scored 0.119 mAP@.5:.95 on validation against 0.182 with the default augmentation
  (that run overfit and stopped early at epoch 20, so it is not a controlled comparison).
* Both models had their best epoch at 30 and were still improving. Test scores are higher than validation scores
  partly because the test split has more United States images, the easiest country.
* Severity labels and video tracking are unvalidated course-demo heuristics.

Full tables, figures and discussion: `python build_site.py --results results --out site`.

## Reproduce the experiments

1. Download RDD2022 (only the train splits are labeled):
   <https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547>
   (also linked from <https://github.com/sekilab/RoadDamageDetector>). Follow the dataset's usage terms.
   Extract so that you have `RDD2022/<Country>/train/images` and `RDD2022/<Country>/train/annotations/xmls`.
2. Set up Python (we used 3.12; exact package versions are in `evidence/pip_freeze.txt`):
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements-model.txt
   ```
3. Run the experiment set (`mps` for Apple Silicon, `0` for an NVIDIA GPU):
   ```bash
   ./run_experiments.sh /path/to/RDD2022 mps
   python collect_results.py --experiment experiment/full --out results/full
   ```
   This trains yolov8n and yolov8s (up to 30 epochs, early-stopping patience 10, 640 px, batch 8, seed 42) on at
   most about 2,800 images per country from Japan, India, Czech, Norway and United_States, scores both on
   validation and test, then trains yolov8n with augmentation off (`train_noaug.yaml`) and scores it on
   validation only. It takes many hours on a laptop. `run_all.sh` is the configurable version
   (`COUNTRIES`, `PER_COUNTRY`, `EPOCHS`, `MODELS`, `SPLITS`, `OUT`).

Seeded runs are not bit-for-bit reproducible on Apple GPUs.

## How the data is prepared

* `rdd2022_manifest.py` builds the image list. RDD2022 has no sequence IDs, so blocks of 25 consecutive file
  numbers within a country are used as a **proxy** group. Similar frames can still cross splits.
* `pipeline.py prepare` converts VOC XML to YOLO labels, splits about 70/15/15 **by group** (split seed 42),
  rejects byte-identical duplicates (re-encoded or near duplicates are not detected), and writes `data.yaml`,
  `audit.json`, `ground_truth.json`, `split_manifest.json` and annotation previews. It refuses to overwrite an
  existing output folder.
* We use `--origin zero` (box coordinates are image-edge coordinates) and `--clip-tol 2`. Labels outside the four
  classes are counted and excluded; an image with only excluded labels gets an empty label file.
* See [docs/data_notes.md](docs/data_notes.md) for what we found when inspecting the data.

## Evaluation

* mAP@0.5 and mAP@0.5:0.95 come from Ultralytics validation.
* `pipeline.py evaluate` and `analyze.py` use our own matcher: confidence-ordered, one-to-one within image and
  class, confidence 0.25 and IoU 0.5. It reports precision, recall and F1 (not AP), false-positive causes and
  recall by box size. These are separate from the Ultralytics numbers.
* Model and threshold choices use the validation split. Our test split is a held-out part of the labeled training
  release, **not** the official challenge test set, so scores are not comparable with the challenge leaderboard.

```bash
python pipeline.py evaluate ground_truth.json predictions.json --out metrics.json --confidence 0.25 --iou 0.5
```

Both files are lists of records with `image_id`, `class_id` (0–3) and `box` `[xmin, ymin, xmax, ymax]` in pixels;
predictions also need `confidence`. Supply only one split's records. `model.py predict` writes this format.

## Demo app

`python app.py --weights <best.pt>` starts a local page for trying the detector on images and short videos.
See [docs/demo_app.md](docs/demo_app.md). Trained weights are not stored in this repository.

## Exploratory extensions

`severity.py` (a rule-based low/medium/high label from box area and class), `tracker.py` and `process_video.py`
(greedy IoU tracking to count damage once across video frames) are course-demo heuristics. We have no severity
labels or tracking ground truth, so **no accuracy is claimed** for them.

## Project page, slides and number check

```bash
python build_site.py --results results --out site        # page, figures and code ZIP
python3 -m venv .venv-slides && .venv-slides/bin/pip install -r requirements-slides.txt
.venv-slides/bin/python make_slides.py --results results --out slides/CS566_Road_Damage.pptx
.venv-slides/bin/python check_numbers.py                 # page, slides and prose against results/
```

Run `build_site.py` from the environment that has the training requirements, or from `.venv-slides`.

## Tests

```bash
python -m unittest discover -s tests -v
```

To check the pipeline without the dataset, run `python demo.py` (it makes synthetic fixtures and refuses to
overwrite `demo_output/`). `model.py` refuses to train or report on synthetic fixtures unless `--smoke` is given,
and smoke output only shows that the code is connected; it is not a result.

## References

* Arya et al., "RDD2022: A multi-national image dataset for automatic road damage detection",
  <https://arxiv.org/abs/2209.08538>. Dataset and label mapping: <https://github.com/sekilab/RoadDamageDetector>
* Ultralytics YOLOv8: <https://docs.ultralytics.com/modes/train/>, <https://docs.ultralytics.com/modes/val/>
