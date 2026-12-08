"""Census of the labeled RDD2022 training data: origin evidence, labels, box sizes, duplicates, EXIF tags.

Usage: python data_census.py /path/to/RDD2022 results/data_census.json
"""
import argparse, hashlib, json, statistics, xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from pipeline import CODES
from rdd2022_manifest import origin_report

def census(root, countries):
    root = Path(root); out = {'countries': {}}; hashes = defaultdict(list); exif = {}
    for c in countries:
        lab = Counter(); mins = Counter(); sizes = Counter(); sides = []; areas = Counter(); empty = degenerate = boxes = beyond = 0
        images = sorted((root / c / 'train' / 'images').glob('*.jpg'))
        for im in images:
            hashes[hashlib.sha256(im.read_bytes()).hexdigest()].append(im.name)
            with Image.open(im) as handle: tag = handle.getexif().get(274, 1)
            if tag != 1: exif[im.name] = tag
            r = ET.parse(root / c / 'train' / 'annotations' / 'xmls' / (im.stem + '.xml')).getroot()
            w = int(r.findtext('size/width')); h = int(r.findtext('size/height')); sizes[f'{w}x{h}'] += 1; targets = 0
            for o in r.findall('object'):
                name = o.findtext('name'); lab[name] += 1
                if name not in CODES: continue
                x1, y1, x2, y2 = [float(o.findtext('bndbox/' + k)) for k in ('xmin', 'ymin', 'xmax', 'ymax')]
                targets += 1; boxes += 1
                beyond += max(-x1, -y1, x2 - w, y2 - h) > 0
                for v in (x1, y1):
                    if v in (0, 1, 2): mins[str(int(v))] += 1
                if not (x1 < x2 and y1 < y2): degenerate += 1; continue
                sides.append(min(x2 - x1, y2 - y1) * 640 / max(w, h)); a = (x2 - x1) * (y2 - y1) / (w * h)
                areas['small' if a < .005 else 'medium' if a < .03 else 'large'] += 1
            empty += targets == 0
        out['countries'][c] = {'images': len(images), 'images_without_target_box': empty, 'target_boxes': boxes,
            'labels': dict(lab.most_common()), 'origin_report': origin_report(root, [c], limit=10**9),
            'target_box_min_coordinate_counts_at_0_1_2': dict(sorted(mins.items())), 'boxes_beyond_image': beyond,
            'degenerate_boxes': degenerate, 'common_image_sizes': dict(sizes.most_common(4)),
            'median_box_short_side_px_at_640': round(statistics.median(sides), 1),
            'pct_boxes_short_side_under_8px_at_640': round(100 * sum(s < 8 for s in sides) / len(sides), 1),
            'box_area_bins': dict(areas)}
    out['duplicate_image_groups'] = [v for v in hashes.values() if len(v) > 1]
    out['exif_orientation_not_1'] = exif
    return out

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('out')
    p.add_argument('--countries', nargs='*', default=['Japan', 'India', 'Czech', 'Norway', 'United_States']); a = p.parse_args()
    result = census(a.root, a.countries); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=2)); print(json.dumps(result, indent=2))
