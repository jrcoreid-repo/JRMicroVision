import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from microvision.person_first import (BoxDetection,BoxTrack,PersonBoxTracker,PersonPoseAssembler,
    PersonFirstBackend,valid_boxes,filter_pose,synthetic_people)
from microvision.focus import FocusSelector
from microvision.face import person_box_head_roi


def box(x,y=20,w=50,h=100):
    return BoxDetection(np.array([x,y,x+w,y+h],float))

def track(i,d,frame=0):
    return BoxTrack(i,d,frame,np.zeros(2))

class PersonFirstTest(unittest.TestCase):
    def test_valid_boxes(self):
        r=valid_boxes([[-10,-10,40,100],[0,0,2,2],[0,0,float('nan'),50]],(80,60,3))
        self.assertEqual(len(r),1)
        np.testing.assert_array_equal(r[0].box,[0,0,40,80]);self.assertIsNone(r[0].confidence)

    def test_order_dropout_and_expiry(self):
        tr=PersonBoxTracker(max_missing=3)
        self.assertEqual([t.id for t in tr.update([box(10),box(200)],0,30)],[1,2])
        r=tr.update([box(202),box(12)],1,30)
        self.assertEqual([(t.id,t.detection.box[0]) for t in r],[(1,12),(2,202)])
        self.assertEqual([t.id for t in tr.update([box(204)],2,30)],[2])
        self.assertEqual([t.id for t in tr.update([box(16),box(206)],3,30)],[1,2])
        self.assertEqual([t.id for t in tr.update([box(16)],8,30)],[3])

    def test_ambiguous_box_abstention(self):
        tr=PersonBoxTracker()
        tr.update([box(10),box(30)],0,30)
        self.assertEqual(tr.update([box(20)],1,30),[])
        self.assertEqual(tr.ambiguous_detections,1)

    def test_area_selection_and_slot_lock(self):
        tr=PersonBoxTracker();f=FocusSelector(4,3,lock=True,min_hits=3)
        initial=[box(i*160,w=20+7*i,h=60+8*i) for i in range(6)]
        for k in range(2):self.assertEqual(f.update(tr.update(initial,k,30),k),[])
        self.assertEqual([t.id for t in f.update(tr.update(initial,2,30),2)],[3,4,5,6])
        f.update([track(1,box(0,w=150,h=300)),track(3,initial[2])],3)
        self.assertEqual(f.slots,[3,4,5,6])

    def test_pose_gap_keeps_id_face_roi_and_resets_motion(self):
        b=box(10);t=track(19,b);assembler=PersonPoseAssembler()
        p=np.column_stack((np.linspace(20,45,17),np.linspace(30,100,17)))
        d=filter_pose(p,np.ones(17),b.box,.35)
        self.assertIsNotNone(d)
        live,_=assembler.assemble(0,30,[t],{19:d});self.assertEqual(live[0].id,19)
        live,analysis=assembler.assemble(1,30,[t],{19:None});self.assertEqual(live,[])
        self.assertEqual(analysis[0].id,19);self.assertTrue(np.isnan(analysis[0].detection.points).all())
        self.assertIsNotNone(person_box_head_roi(analysis[0],(180,180,3)))
        live,_=assembler.assemble(2,30,[t],{19:d});self.assertIsNone(live[0].motion)

    def test_pose_only_selected_and_empty(self):
        backend=PersonFirstBackend.__new__(PersonFirstBackend);backend.threshold=.35
        calls=[]
        def pose(frame,bboxes):
            calls.append(bboxes)
            return np.array([np.tile([(b[0]+b[2])/2,(b[1]+b[3])/2],(17,1)) for b in bboxes]),np.ones((len(bboxes),17))
        backend.pose_model=pose
        frame=np.zeros((300,400,3),np.uint8)
        self.assertEqual(backend.pose(frame,[]),{});self.assertEqual(calls,[])
        r=backend.pose(frame,[track(1,box(10)),track(4,box(200))]);self.assertEqual(set(r),{1,4});self.assertEqual(len(calls[0]),2)
        self.assertIsNone(filter_pose(np.full((17,2),1000),np.ones(17),box(10).box,.35))
        self.assertEqual(len(synthetic_people(frame,0,30,True)),6)

class ForegroundSelectionTest(unittest.TestCase):
    def test_embedded_nms_retains_scores_and_rescales(self):
        from microvision.person_first import decode_yolox_scores
        output=np.array([[[20,30,100,200,.82],[1,1,20,40,.25],[10,10,10,30,.9],[2,2,50,60,float("nan")]]])
        rows=decode_yolox_scores(output,(640,640),.5,.4)
        np.testing.assert_allclose(rows,[[40,60,200,400,.82]])
        det=valid_boxes(rows,(500,500,3))[0]
        self.assertAlmostEqual(det.confidence,.82)

    def test_raw_yolox_objectness_class_score_and_nms(self):
        from microvision.person_first import decode_yolox_scores
        raw=np.zeros((1,21,6)) # 32x32: 16+4+1 cells
        raw[0,0]=[2,2,np.log(2),np.log(2),.9,.8]
        raw[0,1]=[1,2,np.log(2),np.log(2),.8,.8] # same box, lower confidence
        raw[0,2]=[0,0,0,0,.4,.5] # confidence below cutoff
        rows=decode_yolox_scores(raw,(32,32),1,.4)
        np.testing.assert_allclose(rows,[[8,8,24,24,.72]])
        self.assertRaises(RuntimeError,decode_yolox_scores,np.zeros((1,10,6)),(32,32),1)

    def test_delayed_foreground_beats_early_background(self):
        from microvision.focus import ForegroundFocusSelector
        f=ForegroundFocusSelector(4,warmup_frames=10,recent_frames=3,min_hits=3)
        bg=[track(i,BoxDetection(box(i*10,w=30,h=50).box,.98)) for i in range(1,5)]
        fg=[track(i,BoxDetection(box(i*10,w=100,h=180).box,.60)) for i in range(5,9)]
        for k in range(9):
            self.assertEqual(f.update(bg+(fg if k>=5 else []),k),[])
        result=f.update(bg+fg,9)
        self.assertEqual([t.id for t in result],[5,6,7,8])
        f.update(bg,10);self.assertEqual(f.slots,[5,6,7,8])

    def test_conf_breaks_equal_area_and_recent_missing_reserves(self):
        from microvision.focus import ForegroundFocusSelector
        f=ForegroundFocusSelector(1,warmup_frames=4,recent_frames=2,min_hits=3)
        a=track(1,BoxDetection(box(10).box,.9))
        b=track(2,BoxDetection(box(200).box,.5))
        for i in range(3):f.update([a,b],i)
        self.assertEqual(f.update([b],3),[])
        self.assertEqual(f.slots,[1])  # high-score person missing just at lock
        self.assertEqual([t.id for t in f.update([a,b],4)],[1])
