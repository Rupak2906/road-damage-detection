"""Local demo app: upload a road image or video and see the detector's output.

Runs only on this computer (127.0.0.1); uploads stay in a temporary folder. Standard library web server,
so it needs nothing beyond requirements-model.txt. Severity and video event counts are EXPLORATORY.

Usage: python app.py --weights experiment/full/yolov8s/train/weights/best.pt \
           [--thresholds results/severity/thresholds.json] [--device mps]
Then open http://127.0.0.1:8000
"""
import argparse, base64, io, json, re, tempfile, threading, uuid
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pipeline import CODES, NAMES
from severity import record

COLORS = ['#ff4d4d', '#ffb000', '#3aa0ff', '#c264ff']
MAX_UPLOAD = 300 * 1024 * 1024
NO_THRESHOLDS = {'medium_from': 2.0, 'high_from': 2.0}

def analyze_image(data, detect, thresholds):
    """detect(PIL image) -> iterable of (box_xyxy, class_id, confidence). Returns (JPEG bytes, records)."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB'); found = list(detect(im))
    records = []; draw = ImageDraw.Draw(im); line = max(2, im.width // 250); font = ImageFont.load_default(size=max(14, im.width // 45))
    for box, cls, conf in sorted(found, key=lambda f: -f[2]):
        r = record(0, cls, conf, box, im.size, thresholds or NO_THRESHOLDS)
        if not thresholds: r['severity'] = None
        records.append(r); draw.rectangle(r['bbox'], outline=COLORS[cls], width=line)
        text = f"{r['damage_type']} {conf:.2f}"; x, y = r['bbox'][0], max(0, r['bbox'][1] - font.size - 4)
        draw.rectangle(draw.textbbox((x + 2, y), text, font=font), fill=COLORS[cls]); draw.text((x + 2, y), text, fill='black', font=font)
    out = io.BytesIO(); im.save(out, 'JPEG', quality=92)
    return out.getvalue(), records

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Road Damage Detector</title><style>
:root{--bg:#10141a;--card:#1a212b;--line:#2c3746;--fg:#e8edf3;--mut:#98a6b8;--acc:#f0a050}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 16px 60px}h1{margin:0;font-size:1.7rem}.sub{color:var(--mut)}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin-top:16px}
.row{display:flex;gap:16px;flex-wrap:wrap;align-items:center}button,.file{background:var(--acc);color:#14100a;border:0;border-radius:8px;padding:10px 18px;font-weight:600;cursor:pointer}
input[type=file]{display:none}#drop{border:2px dashed var(--line);border-radius:10px;padding:28px;text-align:center;color:var(--mut);margin-top:16px}#drop.over{border-color:var(--acc)}
img,video{max-width:100%;max-height:70vh;border-radius:8px;display:block;margin:0 auto}.stats{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.stat{border:1px solid var(--line);border-left:5px solid;border-radius:8px;padding:8px 14px;min-width:150px}.stat b{display:block;font-size:1.5rem}
table{width:100%;border-collapse:collapse;margin-top:12px}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}.scroll{overflow-x:auto}.note{color:var(--mut);font-size:.85rem}
</style></head><body><main>
<h1>Road Damage Detector</h1><div class="sub">CS 566 · fine-tuned YOLOv8 on RDD2022 · model: <span id="model"></span></div>
<div class="card row"><label class="file">Choose image or video<input id="file" type="file" accept="image/*,video/*"></label>
<label>Confidence ≥ <b id="cv">0.25</b> <input id="conf" type="range" min="0.05" max="0.9" step="0.05" value="0.25"></label>
<span id="status" class="sub" role="status"></span></div>
<div id="drop">…or drop a road image or short video here</div>
<div id="result" class="card" hidden><div class="stats" id="stats"></div><div id="media"></div><div class="scroll" id="table"></div></div>
<p class="note">Detections can be wrong or missed. <b>Severity</b> is an unvalidated rule based on box size and class (we have no severity labels).
<b>Video counts</b> come from a simple tracker and are not validated. Runs locally; files are not uploaded to any outside service.</p>
</main><script>
const INFO=__INFO__;const $=id=>document.getElementById(id);let last=null;
$('model').textContent=INFO.model;
$('conf').oninput=()=>$('cv').textContent=(+$('conf').value).toFixed(2);
$('conf').onchange=()=>last&&send(last);
$('file').onchange=e=>e.target.files[0]&&send(e.target.files[0]);
const drop=$('drop');drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=e=>{e.preventDefault();drop.classList.remove('over');e.dataTransfer.files[0]&&send(e.dataTransfer.files[0])};
function el(tag,text){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n}
function stats(counts){$('stats').replaceChildren(...INFO.classes.map((c,i)=>{const d=el('div');d.className='stat';d.style.borderLeftColor=INFO.colors[i];d.append(el('b',counts[c.code]||0),el('span',c.code+' '+c.name));return d}))}
function table(head,rows){const t=el('table'),h=el('tr');head.forEach(x=>h.append(el('th',x)));t.append(h);rows.forEach(r=>{const tr=el('tr');r.forEach(x=>tr.append(el('td',x??'–')));t.append(tr)});$('table').replaceChildren(t)}
async function send(file){last=file;const video=file.type.startsWith('video/')||/\\.(mp4|mov|m4v|avi)$/i.test(file.name);
 $('status').textContent=video?'Processing video… this can take a few minutes':'Detecting…';$('result').hidden=true;
 try{const res=await fetch((video?'/detect-video':'/detect-image')+'?conf='+$('conf').value,{method:'POST',body:file});const j=await res.json();if(!res.ok)throw new Error(j.error);
  if(video){const v=el('video');v.controls=true;v.autoplay=true;v.muted=true;v.src=j.video_url;const a=el('a','Download annotated video');a.href=j.video_url;a.download='annotated.mp4';a.style.color='var(--acc)';$('media').replaceChildren(v,a);
   stats(j.summary.by_type);table(['Event','Type','Severity (exploratory)','Frames seen','Max confidence'],j.events.map(e=>['#'+e.track_id,e.damage_type,e.severity,e.frames_seen,e.max_confidence.toFixed(2)]));
   $('status').textContent=j.summary.unique_events+' tracked events in '+j.summary.frames+' frames (counts not validated)'}
  else{const img=el('img');img.src=j.image;img.alt='Detections';$('media').replaceChildren(img);const c={};j.detections.forEach(d=>c[d.damage_type]=(c[d.damage_type]||0)+1);stats(c);
   table(['Type','Confidence','Severity (exploratory)','Box (pixels)'],j.detections.map(d=>[d.damage_type,d.confidence.toFixed(2),d.severity,d.bbox.map(Math.round).join(', ')]));
   $('status').textContent=j.detections.length+' detections in '+j.seconds+' s'}
  $('result').hidden=false}catch(err){$('status').textContent='Error: '+err.message}
 $('file').value=''}
</script></body></html>"""

def make_handler(detect_factory, thresholds, model_name, workdir):
    """detect_factory(confidence) -> detect(image: PIL or BGR array)."""
    lock = threading.Lock(); workdir = Path(workdir)
    info = {'model': model_name, 'colors': COLORS, 'classes': [{'code': c, 'name': n.replace('_', ' ')} for c, n in zip(CODES, NAMES)]}
    page = PAGE.replace('__INFO__', json.dumps(info).replace('<', '\\u003c')).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def reply(self, status, body, kind='application/json', extra=()):
            if isinstance(body, dict): body = json.dumps(body).encode()
            self.send_response(status); self.send_header('Content-Type', kind); self.send_header('Content-Length', str(len(body)))
            for k, v in extra: self.send_header(k, v)
            self.end_headers(); self.wfile.write(body)

        def local(self):
            """Reject requests made through other host names or by other websites."""
            host = self.headers.get('Host', ''); origin = self.headers.get('Origin')
            ok = host.split(':')[0] in ('127.0.0.1', 'localhost') and (origin is None or urlparse(origin).netloc == host)
            if not ok: self.reply(403, {'error': 'local requests only'})
            return ok

        def do_GET(self):
            if not self.local(): return
            path = urlparse(self.path).path
            if path == '/': return self.reply(200, page, 'text/html; charset=utf-8')
            m = re.fullmatch(r'/output/([0-9a-f]{32})\.mp4', path)
            f = workdir / m.group(1) / 'annotated.mp4' if m else None
            if not f or not f.exists(): return self.reply(404, {'error': 'not found'})
            data = f.read_bytes(); r = re.fullmatch(r'bytes=(\d+)-(\d*)', self.headers.get('Range', ''))
            if r and int(r.group(1)) < len(data):  # browsers (Safari especially) seek with byte ranges
                a = int(r.group(1)); b = min(int(r.group(2)) if r.group(2) else len(data) - 1, len(data) - 1)
                return self.reply(206, data[a:b + 1], 'video/mp4', [('Content-Range', f'bytes {a}-{b}/{len(data)}'), ('Accept-Ranges', 'bytes')])
            self.reply(200, data, 'video/mp4', [('Accept-Ranges', 'bytes')])

        def do_POST(self):
            if not self.local(): return
            url = urlparse(self.path); length = int(self.headers.get('Content-Length', 0))
            if not 0 < length <= MAX_UPLOAD: return self.reply(413, {'error': 'file is empty or larger than 300 MB'})
            data = self.rfile.read(length)
            try:
                conf = min(.95, max(.01, float(parse_qs(url.query).get('conf', ['0.25'])[0])))
                with lock:
                    if url.path == '/detect-image':
                        import time; start = time.time()
                        jpeg, records = analyze_image(data, detect_factory(conf), thresholds)
                        return self.reply(200, {'image': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode(),
                                                'detections': records, 'seconds': round(time.time() - start, 2)})
                    if url.path == '/detect-video':
                        from process_video import run
                        job = uuid.uuid4().hex; folder = workdir / job; folder.mkdir()
                        (folder / 'input').write_bytes(data)
                        summary = run(folder / 'input', detect_factory(conf), thresholds or NO_THRESHOLDS, folder, source_note='local demo upload')
                        events = json.loads((folder / 'events.json').read_text())
                        if not thresholds:
                            summary['by_severity'] = {}; events = [{**e, 'severity': None} for e in events]
                        return self.reply(200, {'video_url': f'/output/{job}.mp4', 'summary': summary, 'events': events})
                self.reply(404, {'error': 'not found'})
            except Exception as e:  # show the reason in the page instead of dropping the connection
                self.reply(400, {'error': f'{type(e).__name__}: {e}'})
    return Handler

def main():
    p = argparse.ArgumentParser(); p.add_argument('--weights', required=True); p.add_argument('--thresholds')
    p.add_argument('--device', default='mps'); p.add_argument('--port', type=int, default=8000); a = p.parse_args()
    if not Path(a.weights).exists(): raise SystemExit('Weights not found: ' + a.weights)
    from ultralytics import YOLO
    model = YOLO(a.weights)
    def factory(conf):
        def detect(image):
            r = model.predict(image, imgsz=640, conf=conf, device=a.device, verbose=False)[0]
            return list(zip(r.boxes.xyxy.tolist(), (int(c) for c in r.boxes.cls.tolist()), r.boxes.conf.tolist()))
        return detect
    thresholds = json.loads(Path(a.thresholds).read_text())['thresholds_area_ratio'] if a.thresholds else None
    parts = Path(a.weights).resolve().parts; name = '/'.join(parts[-4:-3] + parts[-3:]) if len(parts) > 4 else a.weights
    with tempfile.TemporaryDirectory() as work:
        server = ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(factory, thresholds, name, work))
        print(f'Open http://127.0.0.1:{a.port}  (Ctrl+C to stop)', flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: pass

if __name__ == '__main__': main()
