"""Generate the project webpage (site/index.html + figures + code zip) from committed result files.

Every number comes from results/ (written by run_all.sh + collect_results.py); nothing is typed in by hand.
Interpretive sentences live in results/report_notes.json and are checked by check_numbers.py.

Usage: python build_site.py --results results --out site
"""
import argparse, csv, html, json, shutil, subprocess, zipfile
from pathlib import Path
import report_data as rd

TEAM = ['Rupak Sharma (rsharma224)', 'Heet Joshi (hjoshi6)', 'Devansh Mittal (dmittal9)']
STYLE = """<style>
:root{--bg:#fff;--fg:#1c2530;--mut:#5b6775;--line:#dde3ea;--acc:#b4531a;--card:#f6f8fa}
@media(prefers-color-scheme:dark){:root{--bg:#12161b;--fg:#e6ebf0;--mut:#9aa7b4;--line:#2a323c;--acc:#f0a070;--card:#1a2027}}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,sans-serif}main{max-width:880px;margin:0 auto;padding:32px 16px 80px}
h1{font-size:2rem;margin:.2em 0}h2{margin-top:2.2em;border-bottom:1px solid var(--line);padding-bottom:.2em}h3{margin-top:1.6em}
.sub{color:var(--mut)}table{border-collapse:collapse;width:100%;font-size:.9rem;margin:1em 0;display:block;overflow-x:auto}th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left}th{white-space:nowrap}th{background:var(--card)}
img{max-width:100%;border:1px solid var(--line);border-radius:6px}code{background:var(--card);padding:1px 5px;border-radius:4px}pre{background:var(--card);padding:12px;overflow:auto;border-radius:6px}
.smoke{background:#b00020;color:#fff;padding:12px;border-radius:6px;font-weight:600;margin:1em 0}.note{background:var(--card);border-left:4px solid var(--acc);padding:8px 14px;border-radius:4px}a{color:var(--acc)}
</style>"""
esc = html.escape

def curves(csv_path, out, title):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(csv_path))]
    x = [int(float(r['epoch'])) for r in rows]; fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for k in ('train/box_loss', 'val/box_loss', 'train/cls_loss', 'val/cls_loss'):
        ax[0].plot(x, [float(r[k]) for r in rows], label=k)
    ax[0].set_xlabel('epoch'); ax[0].set_title(title + ': losses'); ax[0].legend(fontsize=7); ax[0].set_ylim(0, 6)
    for k in ('metrics/mAP50(B)', 'metrics/mAP50-95(B)'):
        ax[1].plot(x, [float(r[k]) for r in rows], label=k.split('/')[1])
    ax[1].set_xlabel('epoch'); ax[1].set_title('Validation mAP'); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)

def table(data):
    head, rows = data
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{esc(h)}</th>' for h in head) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{esc(c)}</td>' for c in r) + '</tr>' for r in rows) + '</tbody></table></div>'

def bullets(items):
    return '<ul>' + ''.join(f'<li>{esc(i)}</li>' for i in items) + '</ul>' if items else ''

def img(src, alt):
    return f'<p><img src="{src}" alt="{esc(alt)}" loading="lazy"></p>'

def pairs(counts):
    return ', '.join(f'{k} {v}' for k, v in sorted(counts.items()))

def code_zip(path, root, results):
    """Source, tests, docs and the small result files. No dataset, weights or run folders."""
    patterns = ['*.py', '*.sh', '*.txt', '*.yaml', '*.md', '.gitignore', 'tests/*.py', 'docs/*.md', 'evidence/pip_freeze.txt']
    entries = {str(p.relative_to(root)): p for pat in patterns for p in root.glob(pat)}
    entries.update({'results/' + str(p.relative_to(results)): p for p in results.rglob('*')
                    if p.is_file() and p.suffix in ('.json', '.csv', '.yaml', '.txt', '.png')})
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in sorted(entries): z.write(entries[name], 'road_damage/' + name)

def build(results, out, presentation_url=None):
    d = rd.load(results); out = Path(out); fig = out / 'figures'; fig.mkdir(parents=True, exist_ok=True)
    runs, models, best, audit, notes = d['runs'], d['models'], d['best'], d['audit'], d['notes']
    if any(runs[m][s]['smoke_test'] for m in runs for s in ('val', 'test') if runs[m][s]):
        raise SystemExit('Results are from synthetic/smoke data; refusing to build the page.')
    for m, r in runs.items():
        if (r['dir'] / 'train' / 'results.csv').exists(): curves(r['dir'] / 'train' / 'results.csv', fig / f'{m}_curves.png', m)
    for m in models:
        for s in ('val', 'test'):
            for name in ('qualitative.png', 'analysis.png'): shutil.copy(runs[m]['dir'] / f'analysis_{s}' / name, fig / f'{m}_{s}_{name}')
    plan = runs[best]['plan']; cfg = plan.get('config', {})
    countries = 'Japan, India, Czech Republic, Norway and United States'
    train_rows = [[m, str(r['training']['epochs_run']), str(r['training']['best_epoch'])] for m, r in runs.items() if r['training']]
    micro = runs[best]['test']['fixed_threshold']['micro']
    out_parts = []; add = out_parts.append
    add(f"""<h1>Road Damage Detection with a Fine-Tuned YOLOv8 Detector</h1>
<div class="sub">CS 566 Project · {esc(' · '.join(TEAM))}</div>
<p><a href="road_damage_code.zip">Download source and executable code (ZIP)</a> · """ + (
        f'<a href="{esc(presentation_url)}">Final presentation</a>' if presentation_url else '<span class="sub">Final presentation: link to be added</span>') + '</p>')
    if notes.get('summary'): add('<div class="note">' + bullets(notes['summary']) + '</div>')
    add("""<h2>1. Motivation</h2>
<p>Road inspection is still largely manual. Automatically locating and classifying damage in ordinary road images could make surveys cheaper and more frequent. We target four categories from the RDD2022 benchmark: longitudinal cracks (D00), transverse cracks (D10), alligator cracks (D20) and potholes (D40).</p>""")
    add(f"""<h2>2. Approach</h2>
<p>We fine-tune COCO-pretrained YOLOv8 detectors ({esc(', '.join(models))}) on RDD2022 training images from {countries}, using a subsample of at most about 2,800 images per country. Around the Ultralytics library we built and unit-tested:</p>
<ul><li><b>Annotation conversion.</b> VOC XML to YOLO labels with image-size and bounds checks and explicit exclusion of unsupported classes.</li>
<li><b>Group-based splitting.</b> About 70/15/15 train/validation/test by group with split seed 42; byte-identical duplicates are rejected using SHA-256.</li>
<li><b>Evaluation.</b> Ultralytics mAP@0.5 and mAP@0.5:0.95, plus our own confidence-ordered one-to-one matcher (precision, recall, F1 at confidence 0.25, IoU 0.5), a false-positive breakdown, and recall by box size and country.</li></ul>
<p class="note"><b>Read the scores with this in mind.</b> RDD2022 has no sequence IDs, so a group is a block of 25 consecutive file numbers within a country. Similar frames can still cross splits, which would inflate scores. Our test split is a held-out part of the labeled training release, not the official challenge test set, so these numbers are not comparable with the challenge leaderboard.</p>""")
    add('<h2>3. Implementation</h2>' + table((['Item', 'Value'], [
        ['Training', f"up to {cfg.get('epochs')} epochs, early-stopping patience {cfg.get('patience')}, image size {cfg.get('imgsz')}, batch {cfg.get('batch')}, seed {cfg.get('seed')} (single run per configuration)"],
        ['Software and device', f"Ultralytics {plan.get('ultralytics')}, PyTorch {plan.get('torch')}, Python {plan.get('python')}, device {plan.get('device')}"],
        ['Images', f"{audit['accepted_images']} accepted, {len(audit['rejected_images'])} rejected; train {audit['split_counts']['train']}, validation {audit['split_counts']['val']}, test {audit['split_counts']['test']}"],
        ['Target boxes (all splits)', pairs(audit['class_counts'])],
        ['Ignored labels', pairs(audit['ignored_labels'])]])))
    add(table((['Run', 'Epochs run', 'Best epoch (validation)'], train_rows)))
    add('<p>Reproduce with <code>./run_experiments.sh /path/to/RDD2022 mps</code> (use <code>0</code> for an NVIDIA GPU). Seeded runs are not bit-for-bit reproducible on Apple GPUs because some operators have no deterministic implementation.</p>')
    add('<h2>4. Results</h2><h3>Overall</h3><p>The better model was chosen by validation mAP@0.5:0.95. Each of the two baseline models was scored on the test split once.</p>' + table(rd.main_table(d)))
    add(f'<p>Selected model: <b>{esc(best)}</b>. On the test split at confidence 0.25 it found {micro["tp"]} of {micro["tp"] + micro["fn"]} labeled boxes and produced {micro["fp"]} false positives.</p>')
    add(bullets(notes.get('overall', [])))
    add('<h3>Per class (test split)</h3>' + table(rd.class_table(d)) + bullets(notes.get('per_class', [])))
    aug = rd.augmentation_table(d)
    if aug: add('<h3>Does augmentation help?</h3><p>Same data split and seed; compared on validation only. “Off” disables mosaic, color jitter, translation, scaling, flipping and erasing.</p>' + table(aug) + bullets(notes.get('augmentation', [])))
    add('<h3>Does defect size matter?</h3><p>Test-split recall at confidence 0.25 and IoU 0.5, by box area relative to the image.</p>' + table(rd.size_table(d)) + bullets(notes.get('size', [])))
    ct = rd.country_table(d)
    if ct: add(f'<h3>By country ({esc(best)}, test)</h3><p>Fixed-threshold scores, not mAP. Countries differ in class mix, camera and resolution, so these differences do not isolate a single cause.</p>' + table(ct) + bullets(notes.get('country', [])))
    add('<h3>Training curves</h3>' + ''.join(img(f'figures/{m}_curves.png', f'{m} training curves') for m in runs if (fig / f'{m}_curves.png').exists()))
    causes = runs[best]['test']['false_positive_causes']
    add(f'<h2>5. Failure analysis ({esc(best)}, test)</h2><p>False positives at confidence 0.25 by cause: {esc(pairs(causes))}.</p>')
    add(img(f'figures/{best}_test_analysis.png', 'Threshold sweep and class confusion') + bullets(notes.get('errors', [])))
    if d['failures']:
        shutil.copy(d['results'] / 'failures' / 'failures.png', fig / 'failures.png')
        add('<h3>Selected failure cases</h3><p>Hand-picked to illustrate failure types; they are not a random sample and say nothing about how often each type occurs. The categories are visual judgments, not measured causes. Green = labeled box, red = prediction.</p>' + img('figures/failures.png', 'Selected failure cases'))
        add(bullets([f"{i['category']} ({i['image_id']}): {i['note']}" for i in d['failures']['items']]))
    add('<h3>Images with the most errors</h3><p>Chosen automatically as the images with the most mistakes, so they show the worst cases.</p>' + img(f'figures/{best}_test_qualitative.png', 'Worst-case test images'))
    add('<h2>6. Exploratory extensions</h2><p>These were not part of the evaluated detector and none of them has been validated.</p>')
    if d['severity']:
        t = d['severity']['thresholds_area_ratio']; c = d['severity']['val_level_counts']
        add(f"""<p><b>Severity heuristic.</b> A detection starts as low, medium or high by its box area as a share of the image (cut points {t['medium_from']:.4f} and {t['high_from']:.4f}, the tertiles of {d['severity']['detections_used']} validation detections), and alligator cracks and potholes are raised one level. On those validation detections this gives {c['low']} low, {c['medium']} medium and {c['high']} high. <b>We have no severity labels, so we make no claim that these levels are correct.</b> Apparent size also depends on camera distance and perspective.</p>""")
    add('<p><b>Demo app.</b> <code>app.py</code> is a local page for trying the detector on an image or short video; it is included in the code download.</p>')
    if d['video']:
        v = d['video']
        add(f"<p><b>Video tracking.</b> A greedy IoU tracker counted {v['unique_events']} damage events over {v['frames']} frames. There is no ground truth for this clip, so the count is not validated. Source: {esc(v['source_note'])}</p>")
        if (d['results'] / 'video' / 'annotated.mp4').exists():
            shutil.copy(d['results'] / 'video' / 'annotated.mp4', out / 'demo.mp4'); add('<video controls preload="metadata" src="demo.mp4" style="max-width:100%"></video>')
    else:
        add('<p><b>Video tracking.</b> We wrote a greedy IoU tracker to count each damaged spot once. It is covered by unit tests with scripted detections, but we have not evaluated it on real dashcam footage.</p>')
    add("""<h2>7. Problems encountered</h2><p>Several problems appeared only when the code met the real data and libraries; each code fix except the file permission has a regression test.</p>
<ul><li>Box previews showed only the first eight accepted images, which on RDD2022 were from one country and mostly empty, so they could not verify alignment.</li>
<li>The one-command script was not executable.</li>
<li>Passing a list of image paths to Ultralytics would have loaded every image into memory as one batch (found by reading the library code).</li>
<li>Ultralytics moved a relative output folder under its own run directory, so the trained weights were not where the next step looked.</li>
<li>A few near-zero-confidence predictions had zero area and stopped the error analysis.</li>
<li>Training ran on a laptop. A 30 W charger could not keep up with the training load, and the run paused when the lid was closed.</li></ul>""")
    add('<h2>8. Discussion and limitations</h2>' + bullets(notes.get('discussion', [])) + """<ul>
<li>We trained on a subsample of images from five countries, with one training run per configuration, so small differences should not be over-interpreted.</li>
<li>Some labels outside our four classes are treated as background.</li>
<li>Our box-alignment check was a visual spot check, not an audit of annotation quality.</li>
<li>The original proposal's severity, tracking and dashboard ideas are only exploratory here.</li></ul>""")
    add("""<h2>9. References and data</h2>
<ul><li>Arya et al., “RDD2022: A multi-national image dataset for automatic road damage detection”, <a href="https://arxiv.org/abs/2209.08538">arXiv:2209.08538</a>. Road images shown here come from this dataset (<a href="https://github.com/sekilab/RoadDamageDetector">project page</a>); some contain third-party watermarks, which we left intact.</li>
<li>Ultralytics YOLOv8: <a href="https://docs.ultralytics.com/modes/train/">train</a>, <a href="https://docs.ultralytics.com/modes/val/">validation</a>.</li></ul>""")
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>Road Damage Detection – CS566</title>' + STYLE.replace('</style>', '.scroll{overflow-x:auto}.scroll table{display:table;min-width:100%}code{overflow-wrap:anywhere}</style>') +
            '</head><body><main>' + '\n'.join(out_parts) + '</main></body></html>')
    (out / 'index.html').write_text(page)
    code_zip(out / 'road_damage_code.zip', Path(__file__).resolve().parent, d['results'])
    return out / 'index.html'

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); ap.add_argument('--out', default='site')
    ap.add_argument('--presentation-url'); a = ap.parse_args()
    print('wrote', build(a.results, a.out, a.presentation_url))

if __name__ == '__main__': main()
