"""Reproducible synthetic integration check; no real road images or model predictions."""
import csv,json
from pathlib import Path
from PIL import Image,ImageDraw
from pipeline import prepare,evaluate,CODES

def main():
    root=Path('demo_input');root.mkdir(exist_ok=True);rows=[]
    for i in range(12):
        name=f'fixture_{i:02}'; im=Image.new('RGB',(320,240),(35+i*4,35,35));d=ImageDraw.Draw(im)
        d.text((5,5),'SYNTHETIC TEST IMAGE',fill='white');d.rectangle((40,60,160,150),outline='white');im.save(root/(name+'.png'))
        xml=f'<annotation><size><width>320</width><height>240</height></size><object><name>{CODES[i%4]}</name><bndbox><xmin>40</xmin><ymin>60</ymin><xmax>160</xmax><ymax>150</ymax></bndbox></object></annotation>'
        (root/(name+'.xml')).write_text(xml);rows.append({'id':name,'group':f'group_{i:02}','image':name+'.png','xml':name+'.xml'})
    with (root/'manifest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    result=prepare(root/'manifest.csv','demo_output',synthetic=True)
    gt=[{'image_id':f'a{i}','class_id':i,'box':[0,0,10,10]} for i in range(4)]
    pred=[{**g,'confidence':.9} for g in gt[:3]]
    pred += [{**gt[0],'confidence':.8},{**gt[3],'class_id':0,'confidence':.7}]
    metrics=evaluate(gt,pred)
    assert (metrics['micro']['tp'],metrics['micro']['fp'],metrics['micro']['fn'])==(3,2,1)
    metrics['synthetic']=True;metrics['source']='Hand-constructed predictions; not a trained detector'
    Path('evidence/synthetic_metrics.json').write_text(json.dumps(metrics,indent=2))
    Path('evidence/integration.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));print(json.dumps(metrics['micro']))
if __name__=='__main__':main()
