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
