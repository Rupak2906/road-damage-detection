"""Copy the small, committable outputs of a run into results/ and add a per-country breakdown.

Usage: python collect_results.py --experiment experiment/full --out results/full
Weights, images, labels and raw prediction files stay in experiment/ (not committed).
"""
import argparse, json, shutil
from pathlib import Path
from PIL import Image
from analyze import size_recall
from pipeline import evaluate

COUNTRIES = ['Japan', 'India', 'Czech', 'Norway', 'United_States']
TOP = ['manifest_report.json', 'prepare_audit.json', 'pip_freeze.txt']
PER_MODEL = ['execution_plan.json', 'metrics_val.json', 'metrics_test.json', 'train/results.csv', 'train/args.yaml'] + \
    [f'analysis_{s}/{n}' for s in ('val', 'test') for n in ('summary.json', 'analysis.png', 'qualitative.png')] + \
    [f'evaluation_{s}/{n}' for s in ('val', 'test') for n in ('BoxPR_curve.png', 'confusion_matrix_normalized.png')]

def country_of(image_id):
    return next(c for c in COUNTRIES if image_id.startswith(c + '_'))

def per_country(gt, pred, sizes, confidence=.25):
    """Fixed-threshold scores and size-binned recall for each country (not AP)."""
    out = {}
    for c in COUNTRIES:
        ids = {i for i in sizes if country_of(i) == c}
        if not ids: continue
        g = [x for x in gt if x['image_id'] in ids]; p = [x for x in pred if x['image_id'] in ids and x['confidence'] >= confidence]
        out[c] = {'images': len(ids), 'gt_boxes': len(g), **evaluate(g, p, confidence)['micro'],
                  'recall_by_size': size_recall(g, p, sizes, confidence)}
    return out

def scrub(path, root):
    """Replace this machine's absolute repo path with '.' in copied text files."""
    if path.suffix in ('.json', '.yaml', '.csv', '.txt'):
        path.write_text(path.read_text().replace(str(root), '.'))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--experiment', required=True); ap.add_argument('--out', required=True); a = ap.parse_args()
    exp = Path(a.experiment).resolve(); out = Path(a.out); root = Path(__file__).resolve().parent
    def copy(rel):
        if (exp / rel).exists():
            (out / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(exp / rel, out / rel); scrub(out / rel, root)
    for name in TOP: copy(name)
    gt_all = json.loads((exp / 'prepared' / 'ground_truth.json').read_text()); breakdown = {}
    sizes = {}
    for split in ('val', 'test'):
        sizes[split] = {}
        for f in (exp / 'prepared' / 'images' / split).iterdir():
            with Image.open(f) as im: sizes[split][f.stem] = im.size
    for model in sorted(p.name for p in exp.iterdir() if (p / 'train' / 'results.csv').exists()):
        for rel in PER_MODEL: copy(f'{model}/{rel}')
        for split in ('val', 'test'):
            f = exp / model / f'predictions_{split}.json'
            if not (f.exists() and (exp / model / f'analysis_{split}').exists()): continue
            gt = [g for g in gt_all if g['split'] == split]
            breakdown.setdefault(model, {})[split] = per_country(gt, json.loads(f.read_text()), sizes[split])
    (out / 'per_country.json').write_text(json.dumps(breakdown, indent=2))
    print('collected into', out)

if __name__ == '__main__': main()
