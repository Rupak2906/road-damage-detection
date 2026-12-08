"""RDD-style VOC preparation and fixed-threshold detection evaluation."""
import argparse, csv, hashlib, json, math, random, shutil
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image, ImageDraw

CODES = ['D00', 'D10', 'D20', 'D40']
NAMES = ['longitudinal_crack', 'transverse_crack', 'alligator_crack', 'pothole']

def read_voc(xml, image, origin='zero', clip_tol=0):
    root = ET.parse(xml).getroot()
    with Image.open(image) as im:
        im.load(); w,h=im.size
    if (int(root.findtext('size/width')),int(root.findtext('size/height'))) != (w,h):
        raise ValueError('XML and image dimensions disagree')
    boxes=[]; ignored=Counter()
    for obj in root.findall('object'):
        name=obj.findtext('name')
        if name not in CODES:
            ignored[name]+=1; continue
        b=[float(obj.findtext('bndbox/'+k)) for k in ['xmin','ymin','xmax','ymax']]
        if origin=='voc1': b[0]-=1; b[1]-=1
        if clip_tol and all(math.isfinite(v) for v in b):
            # snap an edge to the image border only if it overshoots by <= clip_tol pixels
            lim=[0,0,w,h]; sign=[-1,-1,1,1]
            b=[(lim[k] if 0<sign[k]*(b[k]-lim[k])<=clip_tol else b[k]) for k in range(4)]
        x1,y1,x2,y2=b
        if not all(math.isfinite(v) for v in b) or not (0<=x1<x2<=w and 0<=y1<y2<=h):
            raise ValueError('invalid or out-of-bounds box')
        boxes.append([CODES.index(name),*b])
    return w,h,boxes,dict(ignored)

def yolo(box,w,h):
    c,x1,y1,x2,y2=box
    return f'{c} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}'

def split_groups(records,seed=42):
    groups=sorted({r['group'] for r in records})
    if len(groups)<3: raise ValueError('Need at least three independent groups')
    random.Random(seed).shuffle(groups)
    nv=max(1,round(.15*len(groups))); nt=max(1,round(.15*len(groups)))
    mapping={g:('val' if i<nv else 'test' if i<nv+nt else 'train') for i,g in enumerate(groups)}
    return {r['id']:mapping[r['group']] for r in records}

def prepare(manifest,out,seed=42,origin='zero',synthetic=False,clip_tol=0):
    manifest=Path(manifest).resolve(); out=Path(out).resolve()
    if out.exists(): raise ValueError('Output already exists; choose a new directory')
    with manifest.open() as stream: rows=list(csv.DictReader(stream))
    ids=[r['id'] for r in rows]
    if len(ids)!=len(set(ids)) or any(not i or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in i) for i in ids):
        raise ValueError('IDs must be unique safe basenames')
    if any(not r.get('group') for r in rows): raise ValueError('Missing group')
    assignments=split_groups(rows,seed); accepted=[]; rejected=[]; ignored=Counter(); hashes={}
    for r in rows:
        try:
            img=(manifest.parent/r['image']).resolve(); xml=(manifest.parent/r['xml']).resolve()
            w,h,boxes,skip=read_voc(xml,img,origin,clip_tol)
            digest=hashlib.sha256(img.read_bytes()).hexdigest()
            if digest in hashes: raise ValueError('Duplicate image content: '+hashes[digest])
            hashes[digest]=r['id']; ignored.update(skip)
            accepted.append((r,img,w,h,boxes,digest))
        except (ValueError,OSError,ET.ParseError,TypeError) as e:
            rejected.append({'id':r['id'],'reason':str(e)})
    out.mkdir(parents=True); counts=Counter(); classes=Counter(); ground=[]; saved=[]
    annotated=sorted(a[0]['id'] for a in accepted if a[4])
    previews=set(random.Random(seed).sample(annotated,min(8,len(annotated))))  # boxed images from across the data
    for r,img,w,h,boxes,digest in accepted:
        split=assignments[r['id']]; counts[split]+=1
        ip=out/'images'/split/(r['id']+img.suffix.lower()); lp=out/'labels'/split/(r['id']+'.txt')
        ip.parent.mkdir(parents=True,exist_ok=True);lp.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(img,ip); lp.write_text('\n'.join(yolo(b,w,h) for b in boxes)+'\n' if boxes else '')
        for b in boxes:
            classes[CODES[b[0]]]+=1; ground.append({'image_id':r['id'],'class_id':b[0],'box':b[1:],'split':split})
        saved.append({'id':r['id'],'group':r['group'],'split':split,'sha256':digest})
        if r['id'] in previews:
            with Image.open(img) as im:
                im=im.convert('RGB'); d=ImageDraw.Draw(im)
                for c,x1,y1,x2,y2 in boxes:
                    d.rectangle((x1,y1,x2,y2),outline='red',width=2); d.text((x1,y1),CODES[c],fill='yellow')
                if synthetic:d.text((5,5),'SYNTHETIC FIXTURE - NOT ROAD DATA',fill='white')
                (out/'previews').mkdir(exist_ok=True);im.save(out/'previews'/(r['id']+'.png'))
    summary={'synthetic':synthetic,'seed':seed,'coordinate_origin':origin,'clip_tolerance_px':clip_tol,'input_images':len(rows),'accepted_images':len(accepted),'rejected_images':rejected,'split_counts':dict(counts),'class_counts':dict(classes),'ignored_labels':dict(ignored),'empty_splits':[s for s in ['train','val','test'] if not counts[s]]}
    for name,value in [('audit',summary),('split_manifest',saved),('ground_truth',ground)]:
        (out/(name+'.json')).write_text(json.dumps(value,indent=2))
    # JSON strings are valid YAML scalars; dataset names are explicit.
    (out/'data.yaml').write_text('path: '+json.dumps(str(out))+'\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n'+''.join(f'  {i}: {n}\n' for i,n in enumerate(NAMES)))
    return summary

def iou(a,b):
    inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union else 0

def evaluate(gt,pred,confidence=.25,threshold=.5):
    if not (0<=confidence<=1 and 0<threshold<=1):raise ValueError('Invalid thresholds')
    for item in gt+pred:
        b=item['box'];c=item['class_id']
        if c not in range(4) or len(b)!=4 or not all(math.isfinite(v) for v in b) or not (b[0]<b[2] and b[1]<b[3]):raise ValueError('Invalid detection')
    for p in pred:
        if not math.isfinite(p['confidence']) or not 0<=p['confidence']<=1:raise ValueError('Invalid confidence')
    result=[]
    for c in range(4):
        truth=[g for g in gt if g['class_id']==c]; used=set();tp=fp=0
        for p in sorted((p for p in pred if p['class_id']==c and p['confidence']>=confidence),key=lambda p:-p['confidence']):
            matches=[(iou(p['box'],g['box']),i) for i,g in enumerate(truth) if i not in used and g['image_id']==p['image_id']]
            overlap,idx=max(matches,default=(0,-1))
            if idx>=0 and overlap>=threshold:tp+=1;used.add(idx)
            else:fp+=1
        result.append({'class':CODES[c],**scores(tp,fp,len(truth)-tp)})
    total=scores(sum(r['tp'] for r in result),sum(r['fp'] for r in result),sum(r['fn'] for r in result))
    return {'confidence_threshold':confidence,'matching_iou':threshold,'micro':total,'per_class':result,'note':'Fixed-threshold counts; not AP or mAP.'}

def scores(tp,fp,fn):
    return dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('manifest');a.add_argument('out');a.add_argument('--seed',type=int,default=42);a.add_argument('--origin',choices=['zero','voc1'],default='zero');a.add_argument('--synthetic',action='store_true');a.add_argument('--clip-tol',type=float,default=0)
    a=sub.add_parser('evaluate');a.add_argument('ground_truth');a.add_argument('predictions');a.add_argument('--out',required=True);a.add_argument('--confidence',type=float,default=.25);a.add_argument('--iou',type=float,default=.5)
    a=p.parse_args()
    if a.command=='prepare':print(json.dumps(prepare(a.manifest,a.out,a.seed,a.origin,a.synthetic,a.clip_tol),indent=2))
    else:
        r=evaluate(json.loads(Path(a.ground_truth).read_text()),json.loads(Path(a.predictions).read_text()),a.confidence,a.iou);Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
