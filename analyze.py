"""Error analysis, figures and results summary for one evaluation split.

Inputs: ground_truth.json (from pipeline.py prepare), predictions_<split>.json (model.py predict),
optionally Ultralytics metrics_<split>.json. Outputs go to --out (summary.json + PNG figures).
"""
import argparse, json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw
from pipeline import evaluate, iou, CODES, NAMES

def match(gt, pred, conf, thr):
    """Same matching rule as pipeline.evaluate; returns per-prediction and per-GT outcomes."""
    pred = [p for p in pred if p['confidence'] >= conf]; used = set(); outcome = {}
    for i, p in sorted(enumerate(pred), key=lambda t: -t[1]['confidence']):
        cands = [(iou(p['box'], g['box']), j) for j, g in enumerate(gt)
                 if j not in used and g['class_id'] == p['class_id'] and g['image_id'] == p['image_id']]
        ov, j = max(cands, default=(0, -1))
        if j >= 0 and ov >= thr: used.add(j); outcome[i] = ('tp', j)
        else: outcome[i] = ('fp', None)
    return pred, outcome, used

def error_breakdown(gt, pred, conf=.25, thr=.5):
    pred, outcome, used = match(gt, pred, conf, thr)
    fp = Counter(); confusion = [[0] * 5 for _ in range(4)]  # rows GT class, cols pred class + 'missed'
    for i, p in enumerate(pred):
        if outcome[i][0] != 'fp': continue
        same = [g for g in gt if g['image_id'] == p['image_id'] and g['class_id'] == p['class_id']]
        other = [g for g in gt if g['image_id'] == p['image_id'] and g['class_id'] != p['class_id'] and iou(p['box'], g['box']) >= thr]
        if other: fp['wrong_class'] += 1
        elif any(iou(p['box'], g['box']) >= thr for g in same): fp['duplicate'] += 1
        elif any(iou(p['box'], g['box']) >= .1 for g in same): fp['localization'] += 1
        else: fp['background'] += 1
    for j, g in enumerate(gt):
        if j in used: confusion[g['class_id']][g['class_id']] += 1; continue
        hit = [p for p in pred if p['image_id'] == g['image_id'] and p['class_id'] != g['class_id'] and iou(p['box'], g['box']) >= thr]
        if hit: confusion[g['class_id']][max(hit, key=lambda p: p['confidence'])['class_id']] += 1
        else: confusion[g['class_id']][4] += 1
    return dict(fp), confusion

def size_recall(gt, pred, sizes, conf=.25, thr=.5):
    """Recall by box area relative to image area (small <0.5%, medium <3%, large >=3%)."""
    _, _, used = match(gt, pred, conf, thr); b = {'small': [0, 0], 'medium': [0, 0], 'large': [0, 0]}
    for j, g in enumerate(gt):
        w, h = sizes[g['image_id']]; x1, y1, x2, y2 = g['box']; a = (x2 - x1) * (y2 - y1) / (w * h)
        k = 'small' if a < .005 else 'medium' if a < .03 else 'large'; b[k][1] += 1; b[k][0] += j in used
    return {k: {'recall': (v[0] / v[1] if v[1] else None), 'gt': v[1]} for k, v in b.items()}

def severity(pred, sizes, conf=.25):
    """EXPLORATORY: area-ratio bins of detections; perspective makes this only a rough visual proxy."""
    c = Counter()
    for p in pred:
        if p['confidence'] < conf: continue
        w, h = sizes[p['image_id']]; x1, y1, x2, y2 = p['box']; a = (x2 - x1) * (y2 - y1) / (w * h)
        c['low' if a < .01 else 'moderate' if a < .05 else 'high'] += 1
    return dict(c)

def gallery(gt, pred, img_dir, out, conf=.25, n=8, tile=320):
    pred = [p for p in pred if p['confidence'] >= conf]; score = Counter()
    ids = sorted({g['image_id'] for g in gt})
    for i in ids:
        g = [x for x in gt if x['image_id'] == i]; p = [x for x in pred if x['image_id'] == i]
        score[i] = abs(len(g) - len(p)) + sum(1 for x in p if all(iou(x['box'], y['box']) < .5 or y['class_id'] != x['class_id'] for y in g))
    pick = [i for i, _ in score.most_common(n)] or ids[:n]
    files = {f.stem: f for f in Path(img_dir).iterdir()}; tiles = []
    for i in pick:
        im = Image.open(files[i]).convert('RGB'); d = ImageDraw.Draw(im); lw = max(2, im.width // 200)
        for g in (x for x in gt if x['image_id'] == i): d.rectangle(g['box'], outline=(0, 220, 0), width=lw); d.text((g['box'][0] + 3, g['box'][1] + 3), CODES[g['class_id']], fill=(0, 255, 0))
        for p in (x for x in pred if x['image_id'] == i): d.rectangle(p['box'], outline=(255, 40, 40), width=lw); d.text((p['box'][0] + 3, p['box'][3] - 12), f"{CODES[p['class_id']]} {p['confidence']:.2f}", fill=(255, 80, 80))
        im.thumbnail((tile, tile)); t = Image.new('RGB', (tile, tile), (20, 20, 20)); t.paste(im, (0, 0)); tiles.append(t)
    cols = 4; rows = (len(tiles) + cols - 1) // cols; sheet = Image.new('RGB', (cols * tile, max(1, rows) * tile), (20, 20, 20))
    for k, t in enumerate(tiles): sheet.paste(t, ((k % cols) * tile, (k // cols) * tile))
    sheet.save(out)

def main():
    p = argparse.ArgumentParser(); p.add_argument('--prepared', required=True); p.add_argument('--predictions', required=True)
    p.add_argument('--split', choices=['val', 'test'], default='test'); p.add_argument('--ultralytics-metrics')
    p.add_argument('--out', required=True); p.add_argument('--confidence', type=float, default=.25); p.add_argument('--iou', type=float, default=.5)
    p.add_argument('--smoke', action='store_true'); a = p.parse_args()
    prep = Path(a.prepared); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    gt = [g for g in json.loads((prep / 'ground_truth.json').read_text()) if g['split'] == a.split]
    pred = json.loads(Path(a.predictions).read_text())
    img_dir = prep / 'images' / a.split; files = {f.stem: f for f in img_dir.iterdir()}
    sizes = {k: Image.open(v).size for k, v in files.items()}
    pred = [x for x in pred if x['image_id'] in files]  # only this split
    metrics = evaluate(gt, pred, a.confidence, a.iou)
    sweep = [{'confidence': c, **evaluate(gt, pred, c, a.iou)['micro']} for c in (.05, .1, .15, .2, .25, .3, .4, .5, .6, .7)]
    fp, conf_m = error_breakdown(gt, pred, a.confidence, a.iou)
    audit = json.loads((prep / 'audit.json').read_text())
    summary = {'smoke_test': a.smoke or bool(audit.get('synthetic')), 'split': a.split, 'images': len(files), 'gt_boxes': len(gt),
               'fixed_threshold': metrics, 'confidence_sweep': sweep, 'false_positive_causes': fp,
               'confusion_rows_gt_cols_pred_then_missed': {'classes': CODES + ['missed'], 'matrix': conf_m},
               'recall_by_size': size_recall(gt, pred, sizes, a.confidence, a.iou),
               'severity_exploratory': severity(pred, sizes, a.confidence), 'data_audit': audit}
    if a.ultralytics_metrics: summary['ultralytics'] = json.loads(Path(a.ultralytics_metrics).read_text())
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    gallery(gt, pred, img_dir, out / 'qualitative.png', a.confidence)
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot([s['confidence'] for s in sweep], [s['precision'] for s in sweep], 'o-', label='precision')
        ax[0].plot([s['confidence'] for s in sweep], [s['recall'] for s in sweep], 's-', label='recall')
        ax[0].plot([s['confidence'] for s in sweep], [s['f1'] for s in sweep], '^-', label='F1'); ax[0].set_xlabel('confidence threshold'); ax[0].legend(); ax[0].set_title(f'{a.split}: threshold sweep (IoU {a.iou})')
        m = conf_m; ax[1].imshow(m, cmap='Blues'); ax[1].set_xticks(range(5), CODES + ['missed']); ax[1].set_yticks(range(4), CODES)
        for i in range(4):
            for j in range(5): ax[1].text(j, i, m[i][j], ha='center', va='center')
        ax[1].set_xlabel('predicted'); ax[1].set_ylabel('ground truth'); ax[1].set_title('Confusion (matched at IoU>=%.1f)' % a.iou)
        fig.tight_layout(); fig.savefig(out / 'analysis.png', dpi=150)
    except ImportError: pass
    print(json.dumps({k: summary[k] for k in ('smoke_test', 'images', 'gt_boxes')} | {'micro': metrics['micro'], 'fp_causes': fp}, indent=2))

if __name__ == '__main__': main()
