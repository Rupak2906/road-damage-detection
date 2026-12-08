# Demo kit (about 35 seconds)

## Sources of every asset

| File | Source |
|---|---|
| `inputs/1_cracks_United_States_002570.jpg` | RDD2022, **our test split** (not used for training) |
| `inputs/2_pothole_Japan_007129.jpg` | RDD2022, **our test split** |
| `inputs/3_failure_tiny_cracks_Norway_004127.jpg` | RDD2022, **our test split** |
| `backup/*_annotated.jpg`, `backup/demo.gif` | Output of our app (yolov8s, confidence 0.25) on the three images above |

RDD2022: Arya et al., arXiv:2209.08538. United States images carry Google watermarks from the dataset; we left them
intact. No outside images are included. If you add one, label it on screen as an "outside example", never as a result.

There is no demo **video**: we have no dashcam clip we are allowed to use, so the tracker is not shown.

## Before recording

```bash
cd ~/Desktop/Desktop/CS566/rdd
./run_app.sh            # wait for "Open http://127.0.0.1:8000"
```

Open http://127.0.0.1:8000 in Chrome. Leave the confidence slider at **0.25**. Open the `demo/inputs` folder in Finder
next to the browser.

## Click script

| Time | Do | Say |
|---|---|---|
| 0:00 | Point at the page | "This is our app. It runs on the laptop with the yolov8s model." |
| 0:05 | Drag `1_cracks_...` onto the page | "A test image it never trained on. Boxes show the damage type and confidence; the table lists each detection." |
| 0:15 | Drag `2_pothole_...` | "Here it finds the pothole. The severity column is an exploratory rule on box size and class, not validated." |
| 0:25 | Drag `3_failure_tiny_cracks_...` | "And a failure: this Norway road has six labeled cracks, five of them small, and the model draws only one box. Small cracks are our biggest weakness." |
| 0:35 | Stop | |

## If the live demo fails

Show `backup/demo.gif` (or the three `backup/*_annotated.jpg` files) and say it is the same app's saved output.
