"""Training, validation and prediction-export entry points (needs Ultralytics).

Modes
  train    fine-tune YOLOv8 on the prepared dataset
  val      Ultralytics validation (mAP@0.5, mAP@0.5:0.95) on --split val|test
  predict  run the detector on a split and write predictions.json for pipeline.py/analyze.py
"""
import argparse, json, platform
from pathlib import Path
import yaml

def export_records(image_id, boxes, classes, confidences):
    """Prediction records for pipeline.py/analyze.py; boxes with no area after rounding are dropped."""
    out = []
    for b, c, s in zip(boxes, classes, confidences):
        b = [round(v, 2) for v in b]
        if b[0] < b[2] and b[1] < b[3]:
            out.append({'image_id': image_id, 'class_id': int(c), 'box': b, 'confidence': round(float(s), 5)})
    return out

def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['train', 'val', 'predict'])
    p.add_argument('--data', required=True); p.add_argument('--weights', default='yolov8n.pt')
    p.add_argument('--config', default='train.yaml'); p.add_argument('--split', choices=['val', 'test'], default='val')
    p.add_argument('--device', default='cpu', help="cpu, 0 (CUDA) or mps (Apple Silicon)")
    p.add_argument('--output', default='runs'); p.add_argument('--name', default='baseline')
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--smoke', action='store_true', help='allow synthetic fixtures; wiring test only, never a result')
    p.add_argument('--epochs', type=int, help='override config epochs'); p.add_argument('--imgsz', type=int, help='override config imgsz')
    p.add_argument('--batch', type=int, help='override config batch')
    p.add_argument('--conf', type=float, default=0.001, help='prediction export confidence floor')
    a = p.parse_args()
    data = Path(a.data).resolve(); config = yaml.safe_load(Path(a.config).read_text()); ds = yaml.safe_load(data.read_text())
    for k, v in (('epochs', a.epochs), ('imgsz', a.imgsz), ('batch', a.batch)):
        if v: config[k] = v
    root = Path(ds['path']); audit = root / 'audit.json'
    if audit.exists() and json.loads(audit.read_text()).get('synthetic') and not a.dry_run and not a.smoke:
        raise ValueError('Refusing model experiment on synthetic pipeline fixtures (use --smoke for a wiring test only)')
    for split in ['train', 'val', 'test']:
        folder = root / ds[split]
        if not folder.is_dir() or not any(folder.iterdir()): raise ValueError('Missing or empty split: ' + split)
    plan = {'mode': a.mode, 'weights': a.weights, 'data': str(data), 'device': a.device, 'split': a.split,
            'config': config, 'dry_run': a.dry_run, 'smoke': a.smoke, 'python': platform.python_version()}
    out = Path(a.output).resolve(); out.mkdir(parents=True, exist_ok=True)  # absolute: Ultralytics moves relative projects under runs/detect/
    (out / 'execution_plan.json').write_text(json.dumps(plan, indent=2))
    if a.dry_run: print(json.dumps(plan, indent=2)); return
    import ultralytics
    from ultralytics import YOLO
    plan['ultralytics'] = ultralytics.__version__
    try:
        import torch; plan['torch'] = torch.__version__
    except Exception: pass
    (out / 'execution_plan.json').write_text(json.dumps(plan, indent=2))
    model = YOLO(a.weights)
    if a.mode == 'train':
        model.train(data=str(data), device=a.device, project=str(out), name=a.name, exist_ok=True, **config)
    elif a.mode == 'val':
        m = model.val(data=str(data), split=a.split, device=a.device, imgsz=config['imgsz'], conf=.001,
                      project=str(out), name='evaluation_' + a.split, exist_ok=True, plots=True)
        names = [ds['names'][i] for i in sorted(ds['names'])]
        res = {'split': a.split, 'smoke': a.smoke, 'precision': float(m.box.mp), 'recall': float(m.box.mr),
               'map50': float(m.box.map50), 'map50_95': float(m.box.map),
               'per_class': {n: {'map50': None, 'map50_95': float(m.box.maps[i])} for i, n in enumerate(names)},
               'note': 'Ultralytics validation metrics (conf=0.001); separate from the fixed-threshold pipeline.py evaluator.'}
        # per-class AP50 only for classes present in the split
        for j, ci in enumerate(m.box.ap_class_index):
            res['per_class'][names[int(ci)]]['map50'] = float(m.box.ap50[j])
        (out / f'metrics_{a.split}.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=2))
    else:
        images = sorted(f for f in (root / ds[a.split]).iterdir() if f.suffix.lower() in ('.jpg', '.jpeg', '.png'))
        preds = []; dropped = 0
        # pass the folder, not a list: Ultralytics loads a list source into memory as one batch
        for r in model.predict(str(root / ds[a.split]), imgsz=config['imgsz'], conf=a.conf, device=a.device, stream=True, verbose=False):
            kept = export_records(Path(r.path).stem, r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())
            dropped += len(r.boxes) - len(kept); preds += kept
        (out / f'predictions_{a.split}.json').write_text(json.dumps(preds))
        print(f'wrote {len(preds)} predictions for {len(images)} images; dropped {dropped} zero-area boxes')

if __name__ == '__main__': main()
