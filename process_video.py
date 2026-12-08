"""EXPLORATORY demo: detect -> severity heuristic -> IoU tracking on a dashcam clip.

Only use footage the team recorded or is licensed to use. Writes annotated.mp4, detections.json,
events.json and summary.json. Counts are NOT validated: there is no ground truth for the clip.

Usage: python process_video.py --video clip.mp4 --weights best.pt --thresholds results/severity/thresholds.json --out experiment/video
"""
import argparse, json
from pathlib import Path
from severity import record
from tracker import IoUTracker, summarize

COLORS = {'low': (0, 200, 0), 'medium': (0, 165, 255), 'high': (0, 0, 255)}  # BGR

def open_writer(path, fps, size):
    """Prefer H.264 so the result plays in a browser; fall back to MPEG-4 Part 2."""
    import cv2
    for codec in ('avc1', 'mp4v'):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened(): return writer
    raise ValueError('No usable MP4 video encoder')

def run(video, detect, thresholds, out, tracker=None, source_note=''):
    """detect(frame_bgr) -> iterable of (box_xyxy, class_id, confidence)."""
    import cv2
    out = Path(out); out.mkdir(parents=True, exist_ok=True); tracker = tracker or IoUTracker()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise ValueError('Cannot open video: ' + str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30; writer = None; records = []; frames = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        h, w = frame.shape[:2]
        if writer is None: writer = open_writer(out / 'annotated.mp4', fps, (w, h))
        found = [record(frames, c, s, b, (w, h), thresholds) for b, c, s in detect(frame)]
        for r in tracker.update(found):
            x1, y1, x2, y2 = map(int, r['bbox']); color = COLORS.get(r['severity'], (255, 200, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, w // 400))
            cv2.putText(frame, f"#{r['track_id']} {r['damage_type']} {r['severity']} {r['confidence']:.2f}", (x1, max(18, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(.5, w / 1800), color, 2)
            records.append(r)
        cv2.putText(frame, 'EXPLORATORY demo: unvalidated severity and counts', (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, max(.45, w / 2000), (255, 255, 255), 1)
        writer.write(frame); frames += 1
    cap.release()
    if writer is None: raise ValueError('Video has no readable frames')
    writer.release()
    events = tracker.events()
    summary = {'exploratory': True, 'source_note': source_note, 'frames': frames, 'fps': fps, 'frame_detections': len(records),
               'tracker': {'iou_threshold': tracker.iou_threshold, 'max_age': tracker.max_age, 'min_hits': tracker.min_hits},
               **summarize(events)}
    for name, value in (('detections', records), ('events', events), ('summary', summary)):
        (out / f'{name}.json').write_text(json.dumps(value, indent=2))
    return summary

def main():
    p = argparse.ArgumentParser(); p.add_argument('--video', required=True); p.add_argument('--weights', required=True)
    p.add_argument('--thresholds', required=True); p.add_argument('--out', required=True); p.add_argument('--device', default='mps')
    p.add_argument('--confidence', type=float, default=.25)
    p.add_argument('--source-note', required=True, help='who recorded the clip / why we may use it'); a = p.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.weights)
    def detect(frame):
        r = model.predict(frame, imgsz=640, conf=a.confidence, device=a.device, verbose=False)[0]
        return zip(r.boxes.xyxy.tolist(), (int(c) for c in r.boxes.cls.tolist()), r.boxes.conf.tolist())
    thresholds = json.loads(Path(a.thresholds).read_text())['thresholds_area_ratio']
    print(json.dumps(run(a.video, detect, thresholds, a.out, source_note=a.source_note), indent=2))

if __name__ == '__main__': main()
