import unittest,tempfile,csv,json,os
from pathlib import Path
from PIL import Image
from pipeline import *

def fixture(root,name='sample',code='D00',box=(10,20,50,60),size=(100,100),declared=None):
    image=root/(name+'.png');Image.new('RGB',size,(len(name),20,30)).save(image)
    w,h=declared or size
    xml=root/(name+'.xml');xml.write_text(f'<annotation><size><width>{w}</width><height>{h}</height></size><object><name>{code}</name><bndbox>'+''.join(f'<{k}>{v}</{k}>' for k,v in zip(['xmin','ymin','xmax','ymax'],box))+'</bndbox></object></annotation>')
    return xml,image
class Checks(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()
    def test_normalization(self):self.assertEqual(yolo([0,10,20,50,60],100,100),'0 0.30000000 0.40000000 0.40000000 0.40000000')
    def test_four_classes(self):
        for i,c in enumerate(CODES):self.assertEqual(read_voc(*fixture(self.root,code=c))[2][0][0],i)
    def test_invalid_box(self):
        with self.assertRaises(ValueError):read_voc(*fixture(self.root,box=(50,20,10,60)))
    def test_out_of_bounds(self):
        with self.assertRaises(ValueError):read_voc(*fixture(self.root,box=(0,0,101,100)))
    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):read_voc(*fixture(self.root,declared=(200,100)))
    def test_unknown_class(self):self.assertEqual(read_voc(*fixture(self.root,code='D99'))[3],{'D99':1})
    def test_one_based(self):self.assertEqual(read_voc(*fixture(self.root,box=(1,1,100,100)),origin='voc1')[2][0],[0,0,0,100,100])
    def test_group_separation(self):
        rows=[{'id':str(i),'group':str(i//2)} for i in range(20)];a=split_groups(rows)
        self.assertEqual(a,split_groups(list(reversed(rows))))
        for i in range(0,20,2):self.assertEqual(a[str(i)],a[str(i+1)])
        self.assertEqual(set(a.values()),{'train','val','test'})
    def test_iou(self):self.assertEqual(iou([0,0,10,10],[0,0,10,10]),1);self.assertEqual(iou([0,0,1,1],[2,2,3,3]),0)
    def test_duplicate_prediction(self):
        g={'image_id':'a','class_id':0,'box':[0,0,10,10]};p={**g,'confidence':.9};r=evaluate([g],[p,p])['micro'];self.assertEqual((r['tp'],r['fp'],r['fn']),(1,1,0))
    def test_wrong_class_and_low_score(self):
        g={'image_id':'a','class_id':0,'box':[0,0,10,10]};r=evaluate([g],[{**g,'class_id':1,'confidence':.9},{**g,'confidence':.1}])['micro'];self.assertEqual((r['tp'],r['fp'],r['fn']),(0,1,1))
    def test_empty_evaluation(self):self.assertEqual(evaluate([],[])['micro']['f1'],0)
    def test_duplicate_image_rejection(self):
        rows=[]
        for i in range(3):
            x,im=fixture(self.root,name='a'+str(i));rows.append({'id':str(i),'group':str(i),'image':im.name,'xml':x.name})
        path=self.root/'manifest.csv'
        with path.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        r=prepare(path,self.root/'out');self.assertEqual(r['accepted_images'],1);self.assertEqual(len(r['rejected_images']),2)
    def test_clip_tolerance(self):
        x,im=fixture(self.root,box=(0,0,101,100))
        self.assertEqual(read_voc(x,im,clip_tol=2)[2][0],[0,0,0,100,100])
        with self.assertRaises(ValueError):read_voc(x,im,clip_tol=0)
        x,im=fixture(self.root,name='far',box=(0,0,110,100))
        with self.assertRaises(ValueError):read_voc(x,im,clip_tol=2)
    def test_error_breakdown(self):
        from analyze import error_breakdown
        g=[{'image_id':'a','class_id':0,'box':[0,0,10,10]},{'image_id':'a','class_id':1,'box':[50,50,60,60]},{'image_id':'b','class_id':2,'box':[0,0,10,10]}]
        p=[{'image_id':'a','class_id':0,'box':[0,0,10,10],'confidence':.9},{'image_id':'a','class_id':0,'box':[0,0,10,10],'confidence':.8},
           {'image_id':'a','class_id':3,'box':[50,50,60,60],'confidence':.7},{'image_id':'b','class_id':2,'box':[80,80,90,90],'confidence':.6}]
        fp,m=error_breakdown(g,p)
        self.assertEqual(fp,{'duplicate':1,'wrong_class':1,'background':1})
        self.assertEqual(m[0][0],1)
        self.assertEqual(m[1][3],1);self.assertEqual(m[2][4],1)
    def test_previews_show_annotated_images_across_sources(self):
        rows=[]
        for i in range(30):  # first 20 ids carry no target box, like the empty images that sort first on RDD2022
            x,im=fixture(self.root,name=f'img{i:02}',code='D00' if i>=20 else 'D99')
            Image.new('RGB',(100,100),(i,20,30)).save(im)
            rows.append({'id':f'img{i:02}','group':f'g{i}','image':im.name,'xml':x.name})
        path=self.root/'manifest.csv'
        with path.open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        prepare(path,self.root/'out')
        shown=sorted(p.stem for p in (self.root/'out'/'previews').glob('*.png'))
        self.assertEqual(len(shown),8)
        self.assertTrue(all(int(n[3:])>=20 for n in shown),shown)
        self.assertNotEqual(shown,[f'img{i}' for i in range(20,28)])  # spread, not simply the first eight
    def test_predict_streams_from_directory(self):
        # Ultralytics loads a *list* source fully into memory as one batch; the split folder is read lazily.
        import sys,types,model
        for split in ('train','val','test'):
            (self.root/'images'/split).mkdir(parents=True);Image.new('RGB',(8,8)).save(self.root/'images'/split/'a.jpg')
        (self.root/'data.yaml').write_text(f'path: {self.root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: a\n')
        seen={}
        class Fake:
            def __init__(s,w):pass
            def predict(s,source,**kw):seen['source']=source;seen['kw']=kw;return []
        fake=types.ModuleType('ultralytics');fake.YOLO=Fake;fake.__version__='fake'
        old=sys.modules.get('ultralytics'),sys.argv
        sys.modules['ultralytics']=fake
        sys.argv=['model.py','predict','--data',str(self.root/'data.yaml'),'--split','val','--output',str(self.root/'run'),
                  '--config',str(Path(model.__file__).parent/'train.yaml')]
        try:model.main()
        finally:
            sys.argv=old[1]
            if old[0] is None:del sys.modules['ultralytics']
            else:sys.modules['ultralytics']=old[0]
        self.assertEqual(Path(seen['source']).resolve(),(self.root/'images'/'val').resolve())
        self.assertTrue(seen['kw']['stream'])
    def test_ultralytics_project_dir_is_absolute(self):
        # Ultralytics relocates a relative `project` under its own runs/detect/, so weights were not where run_all.sh looks.
        import sys,types,model
        for split in ('train','val','test'):
            (self.root/'images'/split).mkdir(parents=True);Image.new('RGB',(8,8)).save(self.root/'images'/split/'a.jpg')
        (self.root/'data.yaml').write_text(f'path: {self.root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: a\n')
        seen={}
        class Fake:
            def __init__(s,w):pass
            def train(s,**kw):seen.update(kw)
        fake=types.ModuleType('ultralytics');fake.YOLO=Fake;fake.__version__='fake'
        old=sys.modules.get('ultralytics'),sys.argv,os.getcwd()
        sys.modules['ultralytics']=fake
        sys.argv=['model.py','train','--data',str(self.root/'data.yaml'),'--output','relative_run',
                  '--config',str(Path(model.__file__).parent/'train.yaml')]
        os.chdir(self.root)
        try:model.main()
        finally:
            os.chdir(old[2]);sys.argv=old[1]
            if old[0] is None:del sys.modules['ultralytics']
            else:sys.modules['ultralytics']=old[0]
        self.assertTrue(Path(seen['project']).is_absolute())
        self.assertEqual(Path(seen['project']).resolve(),(self.root/'relative_run').resolve())
    def test_export_drops_zero_area_predictions(self):
        # real RDD2022: boxes in the letterbox padding are clipped flat onto the image edge and broke analyze.py
        import model
        raw=[([0,5,10,10],0,.9),([9.04,2035.0,190.54,2035.0],3,.001),([4,1,4.001,9],1,.002)]
        kept=model.export_records('a',[r[0] for r in raw],[r[1] for r in raw],[r[2] for r in raw])
        self.assertEqual(kept,[{'image_id':'a','class_id':0,'box':[0,5,10,10],'confidence':.9}])
        evaluate([],kept)
    def test_manifest_builder(self):
        import rdd2022_manifest as rm
        for i in range(6):
            d=self.root/'Japan'/'train'
            (d/'images').mkdir(parents=True,exist_ok=True);(d/'annotations'/'xmls').mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(20,20)).save(d/'images'/f'Japan_{i:06}.jpg')
            (d/'annotations'/'xmls'/f'Japan_{i:06}.xml').write_text('<annotation/>')
        stats,n=rm.build(self.root,self.root/'m.csv',block=2)
        self.assertEqual(n,6);rows=list(csv.DictReader((self.root/'m.csv').open()))
        self.assertEqual(len({r['group'] for r in rows}),3);self.assertEqual(rows[0]['group'],rows[1]['group'])
        stats,n=rm.build(self.root,self.root/'m2.csv',block=2,per_country=3);self.assertEqual(n,4)  # whole blocks only
if __name__=='__main__':unittest.main()
