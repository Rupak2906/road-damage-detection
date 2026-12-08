# Local demo app

```bash
./run_app.sh            # trained yolov8s (selected model), Apple GPU (use ./run_app.sh cpu without one)
```

or, for another model:

```bash
source .venv/bin/activate
python app.py --weights experiment/full/<model>/train/weights/best.pt \
    --thresholds results/severity/thresholds.json
```

Open http://127.0.0.1:8000, then choose or drop a road image or a short video. Stop with Ctrl+C.
Without `--thresholds` the severity column stays empty. Use `--device cpu` on a machine without a GPU.

* Runs only on this computer; uploads go to a temporary folder that is deleted when the app stops.
* Severity is an unvalidated heuristic and video event counts have no ground truth. Say so when showing it.
* For a presentation recording, test-split images give examples the model did not train on. Showing hand-picked
  successes is fine if you say they are selected examples; also show a failure case.
* Only use video the team recorded or is licensed to use.
