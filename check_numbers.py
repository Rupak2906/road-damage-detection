"""Assert that README, site and slides agree with results/.

1. Site: regenerate into a temporary folder; site/index.html must be identical.
2. Slides and talk script: regenerate and compare all slide and speaker-note text, and docs/talk_script.md.
   Speaker notes and the script come from report_notes.json, whose numbers are checked in step 3.
3. Prose: every decimal and every integer of 100 or more in results/report_notes.json, the README
   "Results" section, results/RESULTS.md, docs/qa_cheatsheet.md and demo/README.md must equal a value found in the result files (at the precision written), or be a
   listed method constant. This catches typos and stale values; it cannot judge whether a sentence is
   reasonable, so interpretations still need a human read.

Usage: python check_numbers.py [--skip-slides]
"""
import argparse, csv, json, re, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROSE = ['results/RESULTS.md', 'docs/qa_cheatsheet.md', 'demo/README.md', 'docs/recording_checklist.md']
CONSTANTS = {'500', '1080', '700', '0.5', '0.95', '0.25', '0.1', '0.005', '0.03', '640', '2022', '566', '2800'}
NUMBER = re.compile(r'(?<![\w.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(%?)(?![\w]|\.\d)')

def walk(value):
    if isinstance(value, bool) or value is None: return
    if isinstance(value, (int, float)): yield float(value)
    elif isinstance(value, dict):
        for v in value.values(): yield from walk(v)
    elif isinstance(value, list):
        yield len(value)
        for v in value: yield from walk(v)

def result_values(results):
    """All numbers in the result JSON/CSV files (not the hand-written notes or selections)."""
    values = set()
    for p in Path(results).rglob('*'):
        if p.name == 'report_notes.json' or p.name.endswith('selection.json'): continue
        if p.suffix == '.json':
            text = p.read_text()
            try: values.update(walk(json.loads(text)))
            except json.JSONDecodeError: values.update(float(m) for m in re.findall(r'-?\d+\.?\d*', text))
        elif p.suffix == '.csv' and p.name == 'results.csv':
            for row in csv.DictReader(p.open()):
                values.update(float(v) for v in row.values())
    return values

def derived(results):
    """Numbers the report may state that are simple, declared functions of the result files."""
    import report_data as rd
    d = rd.load(results); out = set()
    for r in d['runs'].values():
        if r['training']: out.update([r['training']['epochs_run'], r['training']['best_epoch'], r['training']['train_hours_wall']])
        for s in ('val', 'test'):
            if not r[s]: continue
            f = r[s]['fixed_threshold']
            for row in [f['micro']] + f['per_class']: out.update([row['tp'] + row['fn'], row['tp'] + row['fp']])
            matrix = r[s]['confusion_rows_gt_cols_pred_then_missed']['matrix']
            out.update([sum(row[-1] for row in matrix), sum(r[s]['false_positive_causes'].values())])
    return out

def unsupported(text, values):
    """Numbers in text that no result value reproduces at the written precision."""
    bad = []
    for m in NUMBER.finditer(text):
        whole, frac, percent = m.group(1).replace(',', ''), m.group(2) or '', m.group(3)
        token = whole + frac
        if token in CONSTANTS or (not frac and not percent and int(whole) < 100): continue
        places = len(frac) - 1 if frac else 0; target = float(token)
        scales = (100, 1) if percent else (1,)
        if not any(abs(round(v * k, places) - target) < 1e-9 for v in values for k in scales): bad.append(m.group(0))
    return bad

def strings(value):
    if isinstance(value, str): yield value
    elif isinstance(value, dict):
        for v in value.values(): yield from strings(v)
    elif isinstance(value, list):
        for v in value: yield from strings(v)

def deck_text(path):
    from pptx import Presentation
    out = []
    for s in Presentation(path).slides:
        for shape in s.shapes:
            if shape.has_text_frame: out.append(shape.text_frame.text)
            if getattr(shape, 'has_table', False) and shape.has_table: out += [c.text for row in shape.table.rows for c in row.cells]
        out.append(s.notes_slide.notes_text_frame.text)
    return out

def key_claims(results):
    """Exact sentences, built from the result files, that each document must contain word for word.
    The value-set check above only shows a number exists somewhere in results/; these pin the headline numbers."""
    import report_data as rd
    d = rd.load(results); b = d['best']; t = d['runs'][b]['test']; u = t['ultralytics']; m = t['fixed_threshold']['micro']
    rows = {mm: {s: d['runs'][mm][s] for s in ('val', 'test') if d['runs'][mm][s]} for mm in d['runs']}
    def row(mm, s, label):
        r = rows[mm][s]; uu = r['ultralytics']; f = r['fixed_threshold']['micro']; tr = d['runs'][mm]['training']
        return (f"| {label} | {s} | {uu['map50']:.3f} | {uu['map50_95']:.3f} | {f['precision']:.3f} | {f['recall']:.3f} | {f['f1']:.3f} | "
                f"{tr['epochs_run']} / {tr['best_epoch']} |")
    pc = u['per_class']; sz = t['recall_by_size']; c = d['per_country'][b]['test']
    return {
        'docs/qa_cheatsheet.md': [
            f"Selected model {b}, test split: mAP@0.5 {u['map50']:.3f}, mAP@0.5:0.95 {u['map50_95']:.3f}. At confidence 0.25 it found {m['tp']} of {m['tp'] + m['fn']}",
            f"(recall {m['recall']:.3f}, precision {m['precision']:.3f})",
            f"Potholes: test mAP@0.5:0.95 {pc['pothole']['map50_95']:.3f}",
            f"Recall rises with box size: {sz['small']['recall']:.2f} small, {sz['medium']['recall']:.2f} medium, {sz['large']['recall']:.2f} large.",
            f"By country: {c['United_States']['recall']:.2f} United States, {c['Norway']['recall']:.2f} Norway."],
        'results/RESULTS.md': [row('yolov8n', 'val', 'yolov8n'), row('yolov8n', 'test', 'yolov8n'),
            row('yolov8n_noaug', 'val', 'yolov8n, augmentation off'), row(b, 'val', f'{b} (selected)'), row(b, 'test', f'{b} (selected)'),
            "Per-class mAP@.5:.95, {}, test: D00 {:.3f}, D10 {:.3f}, D20 {:.3f}, D40 (pothole) {:.3f}.".format(b, *(pc[k]['map50_95'] for k in ('longitudinal_crack', 'transverse_crack', 'alligator_crack', 'pothole'))),
            f"Recall by box size: small {sz['small']['recall']:.3f}, medium {sz['medium']['recall']:.3f}, large {sz['large']['recall']:.3f}."],
        'README.md': [f"| {b} (selected on validation) | {rows[b]['val']['ultralytics']['map50']:.3f} | {rows[b]['val']['ultralytics']['map50_95']:.3f} | "
                      f"{u['map50']:.3f} | {u['map50_95']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} |"]}

def check(root=ROOT, skip_slides=False):
    import build_site
    results = root / 'results'; problems = []
    values = result_values(results) | derived(results)
    notes = json.loads((results / 'report_notes.json').read_text())
    for line in strings(notes):
        # timing marks and image ids are not results
        for bad in unsupported(re.sub(r'\d+:\d\d|\b[A-Za-z_]+_\d{6}\b', '', line), values):
            problems.append(f'report_notes.json: {bad!r} not found in results: {line}')
    readme = (root / 'README.md').read_text()
    section = re.search(r'^## Results\n(.*?)(?=^## |\Z)', readme, re.S | re.M)
    if not section: problems.append('README.md has no "## Results" section')
    else: problems += [f'README.md Results: {b!r} not found in results' for b in unsupported(section.group(1), values)]
    for doc in PROSE:
        body = re.sub(r'```.*?```', '', (root / doc).read_text(), flags=re.S)  # commands are not results
        body = re.sub(r'\d+:\d\d|\b[A-Za-z_]+_\d{6}\b|SHA-256|RDD2022|CRDDC2022|2209\.08538|127\.0\.0\.1:\d+', '', body)
        body = re.sub(r'Python [\d.]+|Ultralytics [\d.]+|PyTorch [\d.]+|M5', '', body)
        problems += [f'{doc}: {b!r} not found in results' for b in unsupported(body, values)]
    for doc, claims in key_claims(results).items():
        text_ = (root / doc).read_text()
        problems += [f'{doc}: expected exact text not found: {cl}' for cl in claims if cl not in text_]
    published = re.search(r'<a href="([^"]+)">Final presentation</a>', (root / 'site' / 'index.html').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        fresh = build_site.build(results, Path(tmp) / 'site', published.group(1) if published else None)
        if fresh.read_text() != (root / 'site' / 'index.html').read_text(): problems.append('site/index.html differs from a fresh build: rebuild it')
        if not skip_slides:
            import make_slides
            deck = make_slides.build(results, Path(tmp) / 'deck.pptx', Path(tmp) / 'talk_script.md')
            if deck_text(deck) != deck_text(root / 'slides' / 'CS566_Road_Damage.pptx'): problems.append('slides differ from a fresh build: rebuild them')
            if (Path(tmp) / 'talk_script.md').read_text() != (root / 'docs' / 'talk_script.md').read_text(): problems.append('docs/talk_script.md differs from a fresh build')
    return problems

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--skip-slides', action='store_true'); a = ap.parse_args()
    problems = check(skip_slides=a.skip_slides)
    print('\n'.join(problems) if problems else 'OK: site, slides, notes and README agree with results/')
    sys.exit(bool(problems))

if __name__ == '__main__': main()
