# Q&A cheat sheet

Short, honest answers. Every number is from `results/` and is checked by `check_numbers.py`.
**If you don't know: say "we didn't measure that."** Don't guess.

Who answers:
* **Rupak**: data and splits (dataset, countries, splitting, duplicates, leakage).
* **Heet**: model and training (YOLOv8, epochs, augmentation, model choice).
* **Devansh**: results and limitations (scores, errors, severity, tracker, demo, next steps).

## Why YOLOv8? (Heet)
A fast one-stage detector with COCO-pretrained weights and a well-tested training tool (Ultralytics), so we could
fine-tune on a laptop GPU. We compared two sizes (n and s); we did **not** compare other architectures.

## Why your own test split? What does it imply? (Rupak)
Only RDD2022's training images have public labels, so we held out part of them: 2111 test images, 2104 validation.
Our numbers are **not comparable with the CRDDC2022 leaderboard**, which uses a different, hidden test set.

## Could there be leakage between splits? (Rupak)
Yes, possibly. The dataset has no sequence IDs, so we grouped blocks of 25 consecutive file numbers and kept each block
in one split. That is a proxy: similar frames could still cross splits, which would make scores look better. We
removed byte-identical duplicates with SHA-256 (1 image), but not near-duplicates. We did not measure the leakage.

## How good is it? (Devansh)
Selected model yolov8s, test split: mAP@0.5 0.435, mAP@0.5:0.95 0.213. At confidence 0.25 it found 1309 of 2989
labeled boxes (recall 0.438, precision 0.615). It misses more than half of the damage.

## How did you choose the model? (Heet)
By validation mAP@0.5:0.95 only: yolov8s 0.194 vs yolov8n 0.182. Both were scored on test once, after training.

## Which class is hardest, and why? (Devansh)
Potholes: test mAP@0.5:0.95 0.108 and recall 0.234 at confidence 0.25. Potholes are also the rarest class in our
data (2274 boxes vs 9619 longitudinal cracks). We did **not** test whether rarity is the cause.

## What else does the error analysis show? (Devansh)
* Recall rises with box size: 0.22 small, 0.48 medium, 0.60 large.
* By country: 0.67 United States, 0.19 Norway. Norway has many very small boxes; we did not prove that is the cause.
* Wrong-class mistakes are rare; most errors are misses. False positives: 378 background, 377 localization.

## Why is test better than validation? (Rupak)
The test split has more United States images (550 vs 279 in validation), and the United States is the easiest
country for both models. So part of the gap is the country mix.

## Did augmentation help? (Heet)
Turning it off made yolov8n worse on validation: mAP@0.5:0.95 0.119 vs 0.182. That run overfit and early stopping
ended it at epoch 20, so it is not a perfectly controlled comparison. One run each.

## Would more training help? (Heet)
Probably: both models had their best validation score at epoch 30, the last epoch. We did not test longer training.

## What does "severity" mean? (Devansh)
A rule: box area as a share of the image (cut points from validation detections), raised one level for alligator
cracks and potholes. **We have no severity labels, so it is unvalidated.** Apparent size also depends on camera
distance.

## Does the tracker work? (Devansh)
It is a simple IoU tracker, tested only with scripted unit tests. We had no dashcam clip we could use, so it was
**not** tested on real video and its counts are unvalidated.

## Why did the scope shrink after the midterm? (Rupak)
We put an evaluated detector first. Training on a laptop took hours per model, so severity, tracking and a dashboard
became small exploratory extras instead of evaluated parts.

## How many runs / seeds? (Heet)
One run per configuration, seed 42. We can't say whether yolov8s's lead is bigger than seed-to-seed variation.

## What would you do next? (Devansh)
Train longer, run several seeds, use a higher input resolution for tiny cracks, and audit the labels behind the
false positives.
