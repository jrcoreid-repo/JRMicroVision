import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.tracker import StableTracker,make_detection,common_displacement
from microvision.focus import FocusSelector
from microvision.continuity import VisualContinuity
from microvision.face import FaceObservation

def subject(x,y=100,partial=False):
    pts=np.array([[0,-40],[-8,-44],[8,-44],[-15,-40],[15,-40],
       [-20,-20],[20,-20],[-28,0],[28,0],[-25,20],[25,20],
       [-15,25],[15,25],[-15,60],[15,60],[-15,90],[15,90]],float)+[x,y]
    scores=np.ones(17)
    if partial:scores[13:]=0
    return make_detection(pts,scores)

class TestStability(unittest.TestCase):
    def test_torso_stable_when_legs_missing(self):
        a,b=subject(100),subject(104,partial=True)
        delta,ok=common_displacement(a,b)
        self.assertTrue(ok);np.testing.assert_allclose(delta,[4,0])
        t=StableTracker()
        self.assertEqual(t.update([a],0,30)[0].id,1)
        self.assertEqual(t.update([b],1,30)[0].id,1)

    def test_motion_tracks_reacquire_after_short_gap(self):
        t=StableTracker(max_missing=20)
        for f in range(6):
            ds=[subject(100+f*4),subject(260-f*2)]
            out=t.update(ds[::-1] if f%2 else ds,f,30)
            self.assertEqual([x.id for x in out],[1,2])
        t.update([subject(248)],6,30)
        t.update([subject(246)],7,30)
        recovered=t.update([subject(244),subject(132)],8,30)
        self.assertEqual([x.id for x in recovered],[1,2])
        self.assertIsNone(recovered[0].motion)

    def test_ambiguous_overlap_abstains(self):
        t=StableTracker()
        t.update([subject(100),subject(104)],0,30)
        out=t.update([subject(102)],1,30)
        self.assertEqual(out,[])
        self.assertEqual(t.ambiguous_detections,1)
        self.assertEqual(t.next_id,3)

    def test_locked_slot_confirmation_and_expiry(self):
        t=StableTracker(max_missing=3)
        f=FocusSelector(1,3,True,min_hits=3)
        for i in range(3):
            result=f.update(t.update([subject(100)],i,30),i)
        self.assertEqual(f.slots,[1])
        f.update(t.update([],6,30),6)
        for i in range(7,11):
            f.update(t.update([subject(300)],i,30),i)
        self.assertEqual(f.slots,[1]) # no silent reassignment to another track

    def test_visual_hold_and_raw_observations_separate(self):
        t=StableTracker()
        tracks=t.update([subject(100)],0,30)
        f=FaceObservation((80,50,120,100),np.zeros((106,2)),np.ones(106),.9,106,0,0,0)
        v=VisualContinuity(hold_frames=2)
        v.update(0,tracks,{1:f},[1])
        v.face_tiles[1]="test tile"
        out,faces=v.update(1,[],{},[1])
        self.assertEqual(out,[]);self.assertEqual(faces,{})
        self.assertIn(1,v.body_hold);self.assertIn(1,v.face_hold)
        v.update(3,[],{},[1])
        self.assertEqual(v.body_hold,{});self.assertEqual(v.face_hold,{})
        self.assertEqual(v.face_tiles,{})

    def test_visual_does_not_mutate_raw(self):
        t=StableTracker();v=VisualContinuity(hold_frames=2)
        first=t.update([subject(100)],0,30)
        v.update(0,first,{},[1])
        raw=t.update([subject(104)],1,30)
        original=raw[0].detection.points.copy()
        visual,_=v.update(1,raw,{},[1])
        np.testing.assert_allclose(raw[0].detection.points,original)
        self.assertNotEqual(visual[0].detection.points[0,0],original[0,0])

if __name__=="__main__":unittest.main()
