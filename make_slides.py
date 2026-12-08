"""Build the 5-minute deck (7 slides, 16:9, speaker notes) and docs/talk_script.md from results/.

Usage: python make_slides.py --results results --out slides/CS566_Road_Damage.pptx
Needs requirements-slides.txt. Bullet text and the spoken script come from results/report_notes.json;
every number in them is checked by check_numbers.py.
"""
import argparse, re
from pathlib import Path
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE
import report_data as rd

INK, MUTED, ACCENT, WARN = RGBColor(0x1C, 0x25, 0x30), RGBColor(0x5B, 0x67, 0x75), RGBColor(0xB4, 0x53, 0x1A), RGBColor(0xB0, 0x00, 0x20)
SPEAKERS = ['Rupak Sharma', 'Heet Joshi', 'Devansh Mittal']
# (speaker, start, end): target 4:40 in total, about 1:35 per presenter
TIMING = [(0, '0:00', '0:25'), (0, '0:25', '1:00'), (0, '1:00', '1:35'), (1, '1:35', '2:25'), (1, '2:25', '3:10'),
          (2, '3:10', '4:00'), (2, '4:00', '4:40')]
ROOT = Path(__file__).resolve().parent
DARK, WHITE, SOFT, CARD = RGBColor(0x14, 0x1B, 0x24), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xC9, 0xD2, 0xDC), RGBColor(0xF3, 0xEE, 0xE8)

def text(slide, left, top, width, height, lines, size=24, color=INK, bold=False):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height)); tf = box.text_frame; tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); p.text = line; p.space_after = Pt(10)
        p.font.size = Pt(size); p.font.color.rgb = color; p.font.bold = bold
    return box

def table(slide, left, top, width, data, size=18, first=2.4, row=.5):
    head, rows = data
    shape = slide.shapes.add_table(len(rows) + 1, len(head), Inches(left), Inches(top), Inches(width), Inches(row * (len(rows) + 1)))
    t = shape.table; t.columns[0].width = Inches(first)
    for j in range(1, len(head)): t.columns[j].width = Inches((width - first) / (len(head) - 1))
    for i, r in enumerate([head] + rows):
        for j, value in enumerate(r):
            cell = t.cell(i, j); cell.text = value; cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if i == 0 else (WHITE if i % 2 else CARD)
            p = cell.text_frame.paragraphs[0]; p.font.size = Pt(size); p.font.bold = i == 0 or j == 0
            p.font.color.rgb = WHITE if i == 0 else INK

def rect(slide, left, top, width, height, color, shape=MSO_SHAPE.RECTANGLE, line=None):
    r = slide.shapes.add_shape(shape, Inches(left), Inches(top), Inches(width), Inches(height)); r.fill.solid(); r.fill.fore_color.rgb = color
    if line: r.line.color.rgb = line; r.line.width = Pt(2)
    else: r.line.fill.background()
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: r.adjustments[0] = .06
    return r

def card(slide, left, top, width, height, heading, lines, size=20, color=ACCENT, line=None):
    """Rounded card with a coloured heading and bullet lines."""
    rect(slide, left, top, width, height, CARD, MSO_SHAPE.ROUNDED_RECTANGLE, line)
    rect(slide, left, top + .25, .08, .45, color)
    text(slide, left + .3, top + .15, width - .5, .6, [heading], size + 2, color, True)
    text(slide, left + .3, top + .8, width - .5, height - .9, ['• ' + l for l in lines], size)

def tile(slide, left, top, width, value, label):
    rect(slide, left, top, width, 1.15, DARK, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(slide, left + .25, top + .08, width - .4, .6, [value], 30, WHITE, True)
    text(slide, left + .25, top + .68, width - .4, .4, [label], 13, SOFT)

def picture(slide, path, left, top, width, height):
    with Image.open(path) as im: w, h = im.size
    scale = min(width / w, height / h); pw, ph = w * scale, h * scale
    slide.shapes.add_picture(str(path), Inches(left + (width - pw) / 2), Inches(top + (height - ph) / 2), Inches(pw), Inches(ph))

def class_chart(d, out):
    """Grouped bars: test mAP@0.5:0.95 per class for each baseline model (values from the result files)."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.6)); w = .8 / len(d['models'])
    for k, m in enumerate(d['models']):
        pc = d['runs'][m]['test']['ultralytics']['per_class']
        vals = [pc[rd.class_key(c)]['map50_95'] for c in rd.CLASSES]
        bars = ax.bar([i + (k - (len(d['models']) - 1) / 2) * w for i in range(4)], vals, w, label=m, color=['#9fb3c8', '#b4531a'][k % 2])
        ax.bar_label(bars, labels=[f'{v:.3f}' for v in vals], fontsize=9, padding=2)
    ax.set_xticks(range(4), [f'{c}\n{n}' for c, n in rd.CLASSES.items()], fontsize=10); ax.set_ylabel('test mAP@0.5:0.95')
    ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False); ax.set_ylim(0, max(ax.get_ylim()[1], .35))
    fig.tight_layout(); fig.savefig(out, dpi=200); plt.close(fig); return out

def build(results, out, script_out=None):
    d = rd.load(results); notes = d['notes']; audit = d['audit']; best = d['best']; script = notes.get('script', {})
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True); fig = out.parent / 'figures'; fig.mkdir(exist_ok=True)
    prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    def slide(number, title):
        s = prs.slides.add_slide(prs.slide_layouts[6])
        rect(s, 0, 0, .18, 7.5, ACCENT)
        text(s, .6, .3, 12.1, .9, [title], 36, INK, True); rect(s, .62, 1.12, 1.3, .06, ACCENT)
        who, start, end = TIMING[number - 1]
        text(s, .6, 6.95, 9, .4, ['CS 566 · Road damage detection on RDD2022'], 12, MUTED); text(s, 12.2, 6.95, .8, .4, [str(number)], 12, MUTED)
        s.notes_slide.notes_text_frame.text = f'{SPEAKERS[who]} | {start}–{end}\n\n' + '\n'.join(script.get(str(number), []))
        return s
    def bullets(s, key, left, top, width, height, size=24):
        text(s, left, top, width, height, ['• ' + b for b in notes.get('slides', {}).get(key, [])], size)

    sl = notes.get('slides', {})
    # 1. Title: dark background, project name, one-line hook, team at the bottom, a real model output on the right
    s = prs.slides.add_slide(prs.slide_layouts[6])
    bg = s.background.fill; bg.solid(); bg.fore_color.rgb = DARK
    band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(.25), Inches(7.5)); band.fill.solid(); band.fill.fore_color.rgb = ACCENT; band.line.fill.background()
    text(s, .8, .9, 7.0, .5, ['CS 566 · COMPUTER VISION · FINAL PROJECT'], 14, SOFT, True)
    text(s, .8, 1.6, 7.0, 2.6, ['Road Damage Detection with YOLOv8'], 48, WHITE, True)
    text(s, .8, 3.9, 6.8, 1.4, [sl.get('tagline', '')], 22, SOFT)
    rule = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(.8), Inches(5.75), Inches(2.0), Inches(.06)); rule.fill.solid(); rule.fill.fore_color.rgb = ACCENT; rule.line.fill.background()
    text(s, .8, 5.95, 7.2, .5, ['Rupak Sharma   ·   Heet Joshi   ·   Devansh Mittal'], 22, WHITE, True)
    picture(s, ROOT / 'demo' / 'backup' / '2_pothole_Japan_007129_annotated.jpg', 8.1, .7, 4.8, 5.6)
    text(s, 8.1, 6.4, 4.8, .5, ['Our model on an RDD2022 test image'], 12, SOFT)
    who, start, end = TIMING[0]
    s.notes_slide.notes_text_frame.text = f'{SPEAKERS[who]} | {start}–{end}\n\n' + '\n'.join(script.get('1', []))

    # 2. Problem statement
    s = slide(2, 'Problem statement')
    box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(.6), Inches(1.45), Inches(12.1), Inches(1.5)); box.fill.solid(); box.fill.fore_color.rgb = CARD; box.line.color.rgb = ACCENT
    box.adjustments[0] = .12; tf = box.text_frame; tf.word_wrap = True; tf.margin_left = tf.margin_right = Inches(.3)
    tf.paragraphs[0].text = sl.get('problem_statement', ''); tf.paragraphs[0].font.size = Pt(24); tf.paragraphs[0].font.color.rgb = INK; tf.paragraphs[0].font.bold = True
    bullets(s, 'problem', .6, 3.25, 6.3, 3.5, 22)
    table(s, 7.3, 3.3, 5.4, (['Class', 'Boxes'], [[f'{c} {n}', str(audit['class_counts'].get(c, 0))] for c, n in rd.CLASSES.items()]), 18, 3.6, .5)

    # 3. Solution: a five-step pipeline
    s = slide(3, 'Our solution')
    steps = [x.split('|', 1) for x in sl.get('solution', [])]; n = len(steps); gap = .3; w = (12.1 - gap * (n - 1)) / n
    for k, (head, body) in enumerate(steps):
        left = .6 + k * (w + gap)
        rect(s, left, 1.6, w, 3.6, CARD, MSO_SHAPE.ROUNDED_RECTANGLE)
        num = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left + .2), Inches(1.8), Inches(.6), Inches(.6)); num.fill.solid(); num.fill.fore_color.rgb = ACCENT; num.line.fill.background()
        num.text_frame.text = str(k + 1); num.text_frame.paragraphs[0].font.size = Pt(18); num.text_frame.paragraphs[0].font.bold = True; num.text_frame.paragraphs[0].font.color.rgb = WHITE
        text(s, left + .15, 2.55, w - .3, .9, [head], 20, INK, True); text(s, left + .15, 3.45, w - .3, 1.8, [body], 15, MUTED)
        if k < n - 1:
            ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left + w + .02), Inches(3.2), Inches(gap - .04), Inches(.35)); ar.fill.solid(); ar.fill.fore_color.rgb = ACCENT; ar.line.fill.background()
    text(s, .6, 5.5, 12.1, 1.2, ['• ' + x for x in sl.get('solution_note', [])], 20)

    sl_ = notes.get('slides', {}); t = d['runs'][best]['test']; tm = t['fixed_threshold']['micro']
    s = slide(4, 'Results')
    tile(s, .6, 1.45, 2.9, f"{t['ultralytics']['map50']:.3f}", f'{best} test mAP@0.5')
    tile(s, 3.7, 1.45, 2.9, f"{tm['recall']:.3f}", 'test recall @ conf 0.25')
    head, rows = rd.main_table(d)
    keep = [0, 3, 4, 5, 6, 7]  # model, test mAP@.5, test mAP@.5:.95, P, R, F1
    table(s, .6, 2.9, 6.0, ([head[i].replace('Test ', '').replace('mAP@.5:.95', 'mAP@.5–.95') for i in keep], [[r[i] for i in keep] for r in rows]), 13, 1.1, .5)
    text(s, .6, 4.45, 6.0, .4, ['Test split, one run per model. Model chosen on validation.'], 13, MUTED)
    rect(s, 6.95, 1.45, 5.8, 3.4, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE, CARD)
    picture(s, class_chart(d, fig / 'per_class_map.png'), 7.05, 1.55, 5.6, 3.2)
    card(s, .6, 5.0, 12.15, 1.8, 'Key findings', sl_.get('results', []), 19)

    s = slide(5, f'Where it fails ({best}, test)')
    rect(s, .6, 1.4, 7.1, 3.25, WHITE, MSO_SHAPE.ROUNDED_RECTANGLE, CARD)
    picture(s, d['runs'][best]['dir'] / 'analysis_test' / 'analysis.png', .7, 1.45, 6.9, 3.15)
    causes = t['false_positive_causes']
    for k, key in enumerate(('background', 'localization', 'wrong_class', 'duplicate')):
        tile(s, .6 + k * 1.82, 4.9, 1.7, str(causes[key]), key.replace('_', ' ') + ' FP')
    for k, (label, path, color) in enumerate((('Correct (test)', d['results'] / 'examples' / 'good.png', ACCENT),
                                              ('Missed (test)', d['results'] / 'failures' / 'bad.png', WARN))):
        left = 8.0 + k * 2.45
        rect(s, left, 1.4, 2.3, 3.4, CARD, MSO_SHAPE.ROUNDED_RECTANGLE)
        text(s, left + .15, 1.5, 2.0, .4, [label], 15, color, True); picture(s, path, left + .1, 1.95, 2.1, 2.75)
    text(s, 8.0, 4.8, 4.75, .4, ['Green = label, red = prediction. Right: hand-picked miss.'], 12, MUTED)
    card(s, 8.0, 5.2, 4.75, 1.65, 'Recall (test, conf 0.25)', sl_.get('errors', []), 16)

    s = slide(6, 'Demo')
    rect(s, .6, 1.4, 5.6, 5.4, CARD, MSO_SHAPE.ROUNDED_RECTANGLE)
    picture(s, ROOT / 'demo' / 'backup' / '2_pothole_Japan_007129_annotated.jpg', .7, 1.5, 5.4, 5.2)
    card(s, 6.6, 1.4, 6.15, 3.3, 'What the app does', sl_.get('demo', []), 20)
    card(s, 6.6, 4.95, 6.15, 1.85, 'Exploratory, unvalidated', ['Severity rule and video tracking: no labels behind them'], 18, WARN, WARN)

    s = slide(7, 'Limitations and takeaways')
    card(s, .6, 1.45, 5.95, 4.2, 'Limitations', sl_.get('limitations', []), 20, WARN)
    card(s, 6.8, 1.45, 5.95, 4.2, 'Takeaways', sl_.get('takeaways', []), 20, ACCENT)
    rect(s, .6, 5.85, 12.15, .95, DARK, MSO_SHAPE.ROUNDED_RECTANGLE)
    text(s, .9, 6.0, 11.6, .7, ['Thank you  ·  Questions?'], 26, WHITE, True)

    prs.save(out)
    if script_out: write_script(script, script_out)
    return out

def write_script(script, path):
    """docs/talk_script.md: the same lines as the speaker notes, with word counts and times at 140 words per minute."""
    lines = ['# Talk script', '', 'Same text as the speaker notes in the deck (generated by `make_slides.py`). '
             'Times are estimates at 140 words per minute.', '']
    per = {}
    for n in range(1, 8):
        who, start, end = TIMING[n - 1]; body = script.get(str(n), []); words = len(re.findall(r"[\w'.%@:-]+", ' '.join(body)))
        per[SPEAKERS[who]] = per.get(SPEAKERS[who], 0) + words
        lines += [f'## Slide {n} · {SPEAKERS[who]} · planned {start}–{end} · {words} words', ''] + body + ['']
    total = sum(per.values())
    lines += ['## Word counts', '', '| Presenter | Words | Estimated time |', '|---|---|---|']
    lines += [f'| {k} | {v} | {v * 60 // 140 // 60}:{v * 60 // 140 % 60:02d} |' for k, v in per.items()]
    lines += [f'| Total | {total} | {total * 60 // 140 // 60}:{total * 60 // 140 % 60:02d} |', '']
    Path(path).write_text('\n'.join(lines))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results', default='results'); ap.add_argument('--out', default='slides/CS566_Road_Damage.pptx')
    ap.add_argument('--script', default='docs/talk_script.md')
    a = ap.parse_args(); print('wrote', build(a.results, a.out, a.script))

if __name__ == '__main__': main()
