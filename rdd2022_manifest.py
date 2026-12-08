"""Build the prepare-step manifest from an extracted RDD2022 download.

Expected layout (as released): <root>/<Country>/train/images/*.jpg and
<root>/<Country>/train/annotations/xmls/*.xml. The official test folders have no
public labels and are ignored. RDD2022 has no sequence metadata, so consecutive
file numbers are grouped into blocks of --block images as a PROXY for collection
sequences. This is an assumption, not a verified property of the data.
"""
import argparse, csv, random, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

def build(root, out_csv, countries=None, block=25, per_country=None, seed=42):
    root = Path(root).resolve(); rows = []; stats = {}
    for cdir in sorted(p for p in root.iterdir() if p.is_dir()):
        if countries and cdir.name not in countries: continue
        imgs = cdir / 'train' / 'images'; xmls = cdir / 'train' / 'annotations' / 'xmls'
        if not imgs.is_dir() or not xmls.is_dir(): continue
        items = []
        for im in sorted(imgs.glob('*.jpg')):
            x = xmls / (im.stem + '.xml')
            if x.exists(): items.append((im, x))
        blocks = defaultdict(list)
        for i, (im, x) in enumerate(items): blocks[i // block].append((im, x))
        keys = sorted(blocks)
        if per_country:  # subsample WHOLE blocks so group structure is preserved
            random.Random(seed).shuffle(keys); chosen = []; n = 0
            for k in keys:
                if n >= per_country: break
                chosen.append(k); n += len(blocks[k])
            keys = sorted(chosen)
        for k in keys:
            for im, x in blocks[k]:
                rows.append({'id': im.stem.replace(' ', '_'), 'group': f'{cdir.name}_blk{k:04d}',
                             'image': str(im.relative_to(root)), 'xml': str(x.relative_to(root))})
        stats[cdir.name] = {'available': len(items), 'selected': sum(len(blocks[k]) for k in keys)}
    out_csv = Path(out_csv).resolve()
    for r in rows:  # absolute paths are supported by pipeline.prepare
        r['image'] = str(root / r['image']); r['xml'] = str(root / r['xml'])
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'group', 'image', 'xml']); w.writeheader(); w.writerows(rows)
    return stats, len(rows)

def origin_report(root, countries=None, limit=2000):
    """Count boxes touching x/y = 0 or the far edge, to help choose --origin."""
    c = Counter(); n = 0
    for cdir in sorted(Path(root).iterdir()):
        if countries and cdir.name not in countries: continue
        for x in sorted((cdir / 'train' / 'annotations' / 'xmls').glob('*.xml'))[:limit]:
            r = ET.parse(x).getroot(); w = int(r.findtext('size/width')); h = int(r.findtext('size/height'))
            for o in r.findall('object'):
                b = [float(o.findtext('bndbox/' + k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]; n += 1
                c['min_is_0'] += b[0] == 0 or b[1] == 0; c['min_is_1'] += b[0] == 1 or b[1] == 1
                c['max_is_size'] += b[2] == w or b[3] == h; c['max_exceeds'] += b[2] > w or b[3] > h
    return {'boxes_checked': n, **c}

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('out_csv')
    p.add_argument('--countries', nargs='*'); p.add_argument('--block', type=int, default=25)
    p.add_argument('--per-country', type=int); p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    import json
    print(json.dumps({'origin_report': origin_report(a.root, a.countries)}, indent=2))
    s, n = build(a.root, a.out_csv, a.countries, a.block, a.per_country, a.seed)
    print(json.dumps({'per_country': s, 'rows': n}, indent=2))
