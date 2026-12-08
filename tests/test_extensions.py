import json,tempfile,unittest
from pathlib import Path
from severity import area_ratio,fit_thresholds,level,record
from tracker import IoUTracker,summarize

T={'medium_from':.01,'high_from':.05}

class Severity(unittest.TestCase):
    def test_area_ratio(self):self.assertAlmostEqual(area_ratio([0,0,10,10],100,100),.01)
    def test_tertiles(self):
        self.assertEqual(fit_thresholds([.6,.1,.3,.2,.5,.4]),{'medium_from':.3,'high_from':.5})
        with self.assertRaises(ValueError):fit_thresholds([.1])
    def test_levels_and_class_raise(self):
        self.assertEqual([level('D00',r,T) for r in (.001,.01,.05)],['low','medium','high'])
        self.assertEqual([level('D40',r,T) for r in (.001,.01,.05)],['medium','high','high'])
    def test_shared_record_fields(self):
        r=record(7,3,.5,[0,0,1,1],(100,100),T)
        self.assertEqual(set(r),{'frame_id','damage_type','confidence','bbox','severity','track_id'})
        self.assertEqual((r['damage_type'],r['track_id']),('D40',None))

def det(frame,box,cls=0):return record(frame,cls,.9,box,(100,100),T)

class Tracking(unittest.TestCase):
    def test_moving_box_is_one_event(self):
        t=IoUTracker(min_hits=3)
        ids={t.update([det(i,[10,10+2*i,40,40+2*i])])[0]['track_id'] for i in range(6)}
        self.assertEqual(len(ids),1);self.assertEqual(summarize(t.events())['unique_events'],1)
    def test_flicker_is_not_counted(self):
        t=IoUTracker(min_hits=3);t.update([det(0,[0,0,10,10])]);t.update([]);self.assertEqual(t.events(),[])
    def test_classes_and_distant_boxes_stay_separate(self):
        t=IoUTracker(min_hits=1)
        out=t.update([det(0,[0,0,10,10],0),det(0,[0,0,10,10],1),det(0,[60,60,90,90],0)])
        self.assertEqual(len({r['track_id'] for r in out}),3)
    def test_gap_longer_than_max_age_starts_new_track(self):
        t=IoUTracker(max_age=2,min_hits=1);a=t.update([det(0,[0,0,10,10])])[0]['track_id']
        for _ in range(2):t.update([])
        self.assertEqual(t.update([det(3,[0,0,10,10])])[0]['track_id'],a)
        for _ in range(3):t.update([])
        self.assertNotEqual(t.update([det(7,[0,0,10,10])])[0]['track_id'],a)

class Video(unittest.TestCase):
    def test_video_wiring(self):
        """Blank frames and a scripted detector: checks I/O only, never a result."""
        try:import cv2,numpy as np
        except ImportError:self.skipTest('OpenCV not installed')
        from process_video import run
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);w=cv2.VideoWriter(str(d/'in.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(160,120))
            for _ in range(5):w.write(np.zeros((120,160,3),np.uint8))
            w.release()
            s=run(d/'in.mp4',lambda f:[([10,10,50,50],3,.8)],T,d/'out')
            self.assertEqual((s['frames'],s['unique_events'],s['by_type']),(5,1,{'D40':1}))
            self.assertTrue((d/'out'/'annotated.mp4').stat().st_size>0)
            self.assertEqual(len(json.loads((d/'out'/'detections.json').read_text())),5)
class Collect(unittest.TestCase):
    def test_per_country_breakdown(self):
        from collect_results import per_country,country_of
        self.assertEqual(country_of('United_States_000001'),'United_States')
        gt=[{'image_id':'Japan_1','class_id':0,'box':[0,0,10,10]},{'image_id':'Norway_1','class_id':0,'box':[0,0,10,10]}]
        r=per_country(gt,[{**gt[0],'confidence':.9}],{'Japan_1':(100,100),'Norway_1':(1000,1000)})
        self.assertEqual((r['Japan']['recall'],r['Norway']['recall']),(1,0))
        self.assertEqual(r['Norway']['recall_by_size']['small']['gt'],1)
        self.assertNotIn('India',r)

class Failures(unittest.TestCase):
    def test_misses_and_background_false_positives(self):
        from failures import failures
        g=[{'image_id':'a','class_id':0,'box':[0,0,10,10]},{'image_id':'a','class_id':1,'box':[20,20,30,30]}]
        p=[{**g[0],'confidence':.9},{'image_id':'a','class_id':0,'box':[80,80,90,90],'confidence':.8},{**g[1],'class_id':2,'confidence':.7}]
        out=failures(g,p)
        self.assertEqual([(f['kind'],f['box']) for f in out],[('miss',[20,20,30,30]),('false_positive',[80,80,90,90])])

class NumberCheck(unittest.TestCase):
    def test_flags_values_not_in_results(self):
        from check_numbers import unsupported
        values={0.41234,14025.0,0.235,3.0}
        self.assertEqual(unsupported('mAP 0.412 on 14,025 images, 23.5% small, 3 runs at IoU 0.5',values),[])
        self.assertEqual(unsupported('mAP 0.413, 14,026 images, recall 61%',values),['0.413','14,026','61%'])

if __name__=='__main__':unittest.main()
