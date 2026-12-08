"""One loader for everything the website, slides and number check report. All values come from results/."""
import csv, json
from pathlib import Path

CLASSES = {'D00': 'Longitudinal crack', 'D10': 'Transverse crack', 'D20': 'Alligator crack', 'D40': 'Pothole'}
NOAUG = 'yolov8n_noaug'

def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default

def training(path):
    """Epochs run and the best epoch (Ultralytics fitness for detection: mAP@0.5:0.95)."""
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(path))]
    best = max(rows, key=lambda r: float(r['metrics/mAP50-95(B)']))
    return {'epochs_run': len(rows), 'best_epoch': int(float(best['epoch'])), 'train_hours_wall': float(rows[-1]['time']) / 3600}

def load(results='results'):
    """results/full holds the run; severity, failures, video and notes are optional siblings."""
    results = Path(results); full = results / 'full'
    models = sorted(p.parent.parent.name for p in full.glob('*/analysis_test/summary.json'))
    if not models: raise SystemExit(f'No finished model runs with test results under {full}')
    runs = {}
    for d in sorted(full.iterdir()):
        if not (d / 'analysis_val' / 'summary.json').exists(): continue
        r = {s: read(d / f'analysis_{s}' / 'summary.json') for s in ('val', 'test')}
        r['training'] = training(d / 'train' / 'results.csv') if (d / 'train' / 'results.csv').exists() else None
        r['plan'] = read(d / 'execution_plan.json', {}); r['dir'] = d
        runs[d.name] = r
    best = max(models, key=lambda m: runs[m]['val']['ultralytics']['map50_95'])  # chosen on validation only
    return {'full': full, 'models': models, 'runs': runs, 'best': best, 'audit': runs[best]['val']['data_audit'],
            'per_country': read(full / 'per_country.json', {}), 'census': read(results / 'data_census.json'),
            'severity': read(results / 'severity' / 'thresholds.json'), 'failures': read(results / 'failures' / 'selection.json'),
            'video': read(results / 'video' / 'summary.json'), 'notes': read(results / 'report_notes.json', {}),
            'results': results}

def fmt(v, n=3):
    return '–' if v is None else f'{v:.{n}f}'

def class_key(code):
    return CLASSES[code].lower().replace(' ', '_')

def main_table(d):
    head = ['Model', 'Val mAP@.5', 'Val mAP@.5:.95', 'Test mAP@.5', 'Test mAP@.5:.95', 'Test P @0.25', 'Test R @0.25', 'Test F1 @0.25']
    rows = [[m] + [fmt(d['runs'][m][s]['ultralytics'][k]) for s in ('val', 'test') for k in ('map50', 'map50_95')] +
            [fmt(d['runs'][m]['test']['fixed_threshold']['micro'][k]) for k in ('precision', 'recall', 'f1')] for m in d['models']]
    return head, rows

def class_table(d, split='test'):
    head = ['Model', 'Class', f'{split.title()} boxes', 'mAP@.5', 'mAP@.5:.95', 'P @0.25', 'R @0.25', 'F1 @0.25']
    rows = []
    for m in d['models']:
        s = d['runs'][m][split]; fixed = {r['class']: r for r in s['fixed_threshold']['per_class']}
        for code, name in CLASSES.items():
            u = s['ultralytics']['per_class'].get(class_key(code), {}); f = fixed[code]
            rows.append([m, f'{code} {name}', str(f['tp'] + f['fn']), fmt(u.get('map50')), fmt(u.get('map50_95')),
                         fmt(f['precision']), fmt(f['recall']), fmt(f['f1'])])
    return head, rows

def augmentation_table(d):
    """Validation only: yolov8n with default Ultralytics augmentation against augmentation switched off."""
    if NOAUG not in d['runs'] or 'yolov8n' not in d['runs']: return None
    head = ['yolov8n, validation split', 'Epochs run', 'Best epoch', 'mAP@.5', 'mAP@.5:.95', 'P @0.25', 'R @0.25', 'F1 @0.25']
    rows = []
    for label, m in (('Default augmentation', 'yolov8n'), ('Augmentation off', NOAUG)):
        r = d['runs'][m]; u = r['val']['ultralytics']; micro = r['val']['fixed_threshold']['micro']; t = r['training'] or {}
        rows.append([label, str(t.get('epochs_run', '–')), str(t.get('best_epoch', '–')), fmt(u['map50']), fmt(u['map50_95'])] +
                    [fmt(micro[k]) for k in ('precision', 'recall', 'f1')])
    return head, rows

def size_table(d, split='test'):
    head = ['Model', 'Small (<0.5% of image)', 'Medium (0.5–3%)', 'Large (≥3%)']
    rows = [[m] + [f"{fmt(v['recall'], 2)} (n={v['gt']})" for v in (d['runs'][m][split]['recall_by_size'][k] for k in ('small', 'medium', 'large'))]
            for m in d['models']]
    return head, rows

def country_table(d, split='test'):
    data = d['per_country'].get(d['best'], {}).get(split)
    if not data: return None
    head = ['Country', 'Images', 'Boxes', 'Precision', 'Recall', 'F1', 'Small-box recall', 'Medium-box recall', 'Large-box recall']
    rows = []
    for c, v in data.items():
        sizes = [f"{fmt(v['recall_by_size'][k]['recall'], 2)} (n={v['recall_by_size'][k]['gt']})" for k in ('small', 'medium', 'large')]
        rows.append([c.replace('_', ' '), str(v['images']), str(v['gt_boxes']), fmt(v['precision']), fmt(v['recall']), fmt(v['f1'])] + sizes)
    return head, rows
