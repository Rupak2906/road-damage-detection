"""EXPLORATORY: greedy IoU tracker used to count unique damage events in a video.

Detections are matched to live tracks of the same class by IoU, highest first. A track survives
`max_age` missed frames and counts as an event once it has been matched in `min_hits` frames.
No motion model: fast camera motion or long gaps split one defect into several events.
Not evaluated against ground-truth tracks.
"""
from collections import Counter
from pipeline import iou

class IoUTracker:
    def __init__(self, iou_threshold=0.3, max_age=5, min_hits=3):
        self.iou_threshold, self.max_age, self.min_hits = iou_threshold, max_age, min_hits
        self.live = []; self.tracks = {}; self._next = 1

    def update(self, detections):
        """detections: shared records for ONE frame. Returns them with track_id filled in."""
        pairs = sorted(((iou(t['box'], d['bbox']), ti, di) for ti, t in enumerate(self.live) for di, d in enumerate(detections)
                        if t['damage_type'] == d['damage_type']), reverse=True)
        used_t, used_d, out = set(), set(), [dict(d) for d in detections]
        for overlap, ti, di in pairs:
            if overlap < self.iou_threshold or ti in used_t or di in used_d: continue
            used_t.add(ti); used_d.add(di); self._hit(self.live[ti], out[di])
        for di, d in enumerate(out):
            if di not in used_d:
                t = {'id': self._next, 'damage_type': d['damage_type'], 'box': d['bbox'], 'age': 0, 'hits': 0, 'records': []}
                self._next += 1; self.tracks[t['id']] = t; self.live.append(t); used_t.add(len(self.live) - 1); self._hit(t, d)
        for ti, t in enumerate(self.live):
            if ti not in used_t: t['age'] += 1
        self.live = [t for t in self.live if t['age'] <= self.max_age]
        return out

    def _hit(self, track, det):
        det['track_id'] = track['id']; track['box'] = det['bbox']; track['age'] = 0; track['hits'] += 1; track['records'].append(det)

    def events(self):
        """One entry per confirmed track; severity is the highest level seen on it."""
        order = ['low', 'medium', 'high']; out = []
        for t in self.tracks.values():
            if t['hits'] < self.min_hits: continue
            best = max(t['records'], key=lambda r: r['confidence'])
            out.append({'track_id': t['id'], 'damage_type': t['damage_type'], 'frames_seen': t['hits'],
                        'first_frame': t['records'][0]['frame_id'], 'last_frame': t['records'][-1]['frame_id'],
                        'max_confidence': best['confidence'],
                        'severity': max((r['severity'] for r in t['records']), key=order.index)})
        return out

def summarize(events):
    return {'unique_events': len(events), 'by_type': dict(Counter(e['damage_type'] for e in events)),
            'by_severity': dict(Counter(e['severity'] for e in events))}
