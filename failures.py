"""Failure-case review from saved predictions.

  candidates  write numbered crop sheets of misses and confident background false positives, grouped by
              measurable cues (tiny box, dark crop, low sharpness, confident false positive)
  render      draw the figure for a hand-picked selection file

Candidate groups are automatic cues only. The category in a selection file ("shadow", "blur", ...) is a
human or reviewer VISUAL JUDGEMENT, not a measured cause.
Green = ground truth, red = prediction.
"""
import argparse, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageStat
from analyze import match
from pipeline import CODES, iou

def failures(gt, pred, conf=.25, thr=.5):
    """Missed ground-truth boxes, and false positives overlapping no ground truth (IoU < 0.1)."""
    kept, outcome, used = match(gt, pred, conf, thr)
    out = [{'kind': 'miss', **g} for j, g in enumerate(gt) if j not in used]
    by = {}
    for g in gt: by.setdefault(g['image_id'], []).append(g)
    out += [{'kind': 'false_positive', **p} for i, p in enumerate(kept)
            if outcome[i][0] == 'fp' and all(iou(p['box'], g['box']) < .1 for g in by.get(p['image_id'], []))]
    return out

def crop(files, item, gt, pred, conf=.25, tile=400):
    """Context crop around one failure with all nearby boxes drawn."""
    im = Image.open(files[item['image_id']]).convert('RGB'); x1, y1, x2, y2 = item['box']
    side = max(2.5 * max(x2 - x1, y2 - y1), .3 * min(im.size)); cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = min(side, min(im.size)); left = min(max(0, cx - side / 2), im.width - side); top = min(max(0, cy - side / 2), im.height - side)
    c = im.crop((round(left), round(top), round(left + side), round(top + side))).resize((tile, tile), Image.LANCZOS)
    d = ImageDraw.Draw(c); s = tile / side
    for records, color in ((gt, (0, 230, 0)), ([p for p in pred if p['confidence'] >= conf], (255, 40, 40))):
        for r in records:
            if r['image_id'] != item['image_id']: continue
            b = [(r['box'][0] - left) * s, (r['box'][1] - top) * s, (r['box'][2] - left) * s, (r['box'][3] - top) * s]
            if b[2] < 0 or b[3] < 0 or b[0] > tile or b[1] > tile: continue
            d.rectangle(b, outline=color, width=2)
            label = CODES[r['class_id']] + (f" {r['confidence']:.2f}" if 'confidence' in r else '')
            d.text((max(2, b[0] + 2), max(2, b[1] + 2) if 'confidence' not in r else min(tile - 16, b[3] - 14)), label, fill=color)
    return c

def cues(files, item):
    im = Image.open(files[item['image_id']]).convert('L'); w, h = im.size; x1, y1, x2, y2 = item['box']
    box = im.crop((int(x1), int(y1), max(int(x1) + 1, int(x2)), max(int(y1) + 1, int(y2))))
    small = im.resize((640, max(1, round(640 * h / w))))
    return {'area_ratio': (x2 - x1) * (y2 - y1) / (w * h), 'brightness': ImageStat.Stat(box).mean[0],
            'sharpness': ImageStat.Stat(small.filter(ImageFilter.FIND_EDGES)).var[0]}

def sheet(tiles, labels, out, cols=4, tile=400):
    rows = (len(tiles) + cols - 1) // cols; s = Image.new('RGB', (cols * tile, max(1, rows) * (tile + 22)), (20, 20, 20)); d = ImageDraw.Draw(s)
    for k, (t, text) in enumerate(zip(tiles, labels)):
        x, y = (k % cols) * tile, (k // cols) * (tile + 22); s.paste(t, (x, y + 22)); d.text((x + 4, y + 5), text, fill=(255, 255, 255))
    s.save(out)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['candidates', 'render'])
    ap.add_argument('--prepared', required=True); ap.add_argument('--predictions', required=True); ap.add_argument('--split', default='test')
    ap.add_argument('--selection'); ap.add_argument('--out', required=True); ap.add_argument('--per-group', type=int, default=16); a = ap.parse_args()
    prep = Path(a.prepared); files = {f.stem: f for f in (prep / 'images' / a.split).iterdir()}
    gt = [g for g in json.loads((prep / 'ground_truth.json').read_text()) if g['split'] == a.split]
    pred = [p for p in json.loads(Path(a.predictions).read_text()) if p['image_id'] in files]
    out = Path(a.out)
    if a.mode == 'render':
        items = json.loads(Path(a.selection).read_text())['items']
        sheet([crop(files, i, gt, pred) for i in items], [f"{i['category']} | {i['kind'].replace('_', ' ')} | {i['image_id']}" for i in items], out)
        return
    out.mkdir(parents=True, exist_ok=True); every = failures(gt, pred)
    misses = [dict(f, **cues(files, f)) for f in every if f['kind'] == 'miss']
    fps = sorted((f for f in every if f['kind'] == 'false_positive'), key=lambda f: -f['confidence'])
    groups = {'tiny_miss': sorted(misses, key=lambda f: f['area_ratio']), 'dark_miss': sorted(misses, key=lambda f: f['brightness']),
              'low_sharpness_miss': sorted(misses, key=lambda f: f['sharpness']), 'confident_false_positive': fps}
    index = {}
    for name, items in groups.items():
        seen = set(); picked = []
        for f in items:
            if f['image_id'] not in seen: picked.append(f); seen.add(f['image_id'])
            if len(picked) == a.per_group: break
        index[name] = picked
        sheet([crop(files, f, gt, pred) for f in picked], [f"{n} {f['image_id']}" for n, f in enumerate(picked)], out / f'{name}.png')
    (out / 'candidates.json').write_text(json.dumps(index, indent=1))
    print({k: len(v) for k, v in index.items()}, 'misses', len(misses), 'background fp', len(fps))

if __name__ == '__main__': main()
