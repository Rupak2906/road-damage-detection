"""EXPLORATORY course-demo heuristic: rule-based low/medium/high severity. NOT validated.

We have no severity labels, so no accuracy can be claimed. A box's level comes from its area as a
fraction of the image (cut points = tertiles of detections on the VALIDATION split, then frozen),
and alligator cracks (D20) and potholes (D40) are raised one level. Both rules are our own assumptions.
Apparent area also depends on camera distance and perspective.

Usage: python severity.py --predictions <predictions_val.json> --images <prepared/images/val> --out results/severity/thresholds.json
"""
import argparse, json
from collections import Counter
from pathlib import Path
from PIL import Image
from pipeline import CODES

LEVELS = ['low', 'medium', 'high']
RAISED = {'D20', 'D40'}

def area_ratio(box, width, height):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1]) / (width * height)

def fit_thresholds(ratios):
    """Tertile cut points of area ratios (call with validation-split detections only)."""
    if len(ratios) < 3: raise ValueError('Need at least three detections to set thresholds')
    s = sorted(ratios)
    return {'medium_from': s[len(s) // 3], 'high_from': s[2 * len(s) // 3]}

def level(damage_type, ratio, thresholds):
    i = 2 if ratio >= thresholds['high_from'] else 1 if ratio >= thresholds['medium_from'] else 0
    return LEVELS[min(2, i + (damage_type in RAISED))]

def record(frame_id, class_id, confidence, box, size, thresholds, track_id=None):
    """The detection record shared by the severity, tracking and video code."""
    code = CODES[class_id]
    return {'frame_id': frame_id, 'damage_type': code, 'confidence': round(float(confidence), 5),
            'bbox': [round(float(v), 2) for v in box],
            'severity': level(code, area_ratio(box, *size), thresholds), 'track_id': track_id}

def main():
    p = argparse.ArgumentParser(); p.add_argument('--predictions', required=True); p.add_argument('--images', required=True)
    p.add_argument('--out', required=True); p.add_argument('--confidence', type=float, default=.25); a = p.parse_args()
    folder = Path(a.images)
    if folder.name != 'val': raise SystemExit('Thresholds must be set on the validation split (images/val)')
    files = {f.stem: f for f in folder.iterdir()}; sizes = {}
    preds = [x for x in json.loads(Path(a.predictions).read_text()) if x['confidence'] >= a.confidence and x['image_id'] in files]
    for i in {x['image_id'] for x in preds}:
        with Image.open(files[i]) as im: sizes[i] = im.size
    thresholds = fit_thresholds([area_ratio(x['box'], *sizes[x['image_id']]) for x in preds])
    counts = Counter(record(x['image_id'], x['class_id'], x['confidence'], x['box'], sizes[x['image_id']], thresholds)['severity'] for x in preds)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    result = {'exploratory': True, 'validated_against_labels': False, 'fit_split': 'val', 'confidence': a.confidence,
              'detections_used': len(preds), 'thresholds_area_ratio': thresholds, 'raised_one_level': sorted(RAISED),
              'val_level_counts': {k: counts.get(k, 0) for k in LEVELS}}
    out.write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
