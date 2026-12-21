import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.tracker import Tracker, make_detection, pose_distance

def person(x,y=100,changed=False):
    p=np.array([[i%5*12,i//5*30] for i in range(17)],dtype=float)+[x,y]
    if changed:p[9,0]+=25;p[10,0]+=25;p[11,0]+=25;p[12,0]+=25;p[13,0]+=25;p[14,0]+=25
    return make_detection(p,np.ones(17))

class TestTracker(unittest.TestCase):
    def test_persistence_reordered(self):
        tr=Tracker()
        a=tr.update([person(10),person(400)],0,30)
        b=tr.update([person(402),person(12)],1,30)
        self.assertEqual([x.id for x in a],[1,2])
        self.assertEqual(b[0].id,1)
        self.assertLess(b[0].detection.box[0],100)
        self.assertGreater(b[1].detection.box[0],300)
    def test_expired_track_not_reused(self):
        tr=Tracker(max_missing=2)
        tr.update([person(10)],0,30)
        tr.update([],3,30)
        self.assertEqual(tr.update([person(10)],4,30)[0].id,2)
    def test_pose_distance_translation(self):
        self.assertAlmostEqual(pose_distance(person(10),person(20)),0)
    def test_missing_pose(self):
        self.assertIsNone(make_detection(np.zeros((17,2)),np.zeros(17)))
    def test_motion_calculated(self):
        tr=Tracker()
        tr.update([person(10)],0,30)
        found=tr.update([person(10,changed=True)],1,30)
        self.assertIsNotNone(found[0].motion)
        self.assertGreater(found[0].motion,0)
    def test_short_occlusion(self):
        tr=Tracker(max_missing=5)
        tr.update([person(10)],0,30)
        tr.update([],1,30)
        restored=tr.update([person(12)],2,30)[0]
        self.assertEqual(restored.id,1)
        self.assertIsNone(restored.motion)
        self.assertIsNotNone(tr.update([person(13)],3,30)[0].motion)

if __name__=="__main__":
    unittest.main()
