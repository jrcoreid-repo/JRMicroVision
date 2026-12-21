import sys,unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.face import FaceObservation
from microvision.facial_activity import FacialActivity,deformation_percent,quality

def observation():
    theta=np.linspace(0,2*np.pi,106,endpoint=False)
    p=np.column_stack((60+30*np.cos(theta),60+36*np.sin(theta)))
    return FaceObservation((20,20,100,100),p,np.ones(106),.99,106,0.,0.,0.)

class TestFacialActivity(unittest.TestCase):
    def test_rigid_similarity_is_removed(self):
        ref=observation()
        a=.25
        rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        current=replace(ref,points=1.2*ref.points@rot+np.array([15,22]))
        self.assertAlmostEqual(deformation_percent(ref,current),0.,places=7)
    def test_nonrigid_change_positive(self):
        ref=observation()
        p=ref.points.copy();p[10:50,1]+=6
        current=replace(ref,points=p)
        self.assertGreater(deformation_percent(ref,current),1)
    def test_invalid_landmarks_are_unavailable(self):
        ref=observation();s=ref.scores.copy();s[:60]=0
        current=replace(ref,scores=s,count=46)
        self.assertIsNone(deformation_percent(ref,current))
        self.assertEqual(quality(current),"LOW LANDMARKS")
        self.assertEqual(quality(replace(ref,box=(0,0,20,20))),"FACE TOO SMALL")
    def test_dropouts_clear_history_and_no_zero_imputation(self):
        a=FacialActivity(10);f=observation()
        a.update(0,{1:f},[1]);a.update(1,{1:f},[1])
        self.assertNotIn(1,a.values)
        a.update(2,{1:f},[1]);self.assertAlmostEqual(a.values[1],0)
        a.update(3,{},[1]);self.assertNotIn(1,a.values)
        a.update(4,{1:f},[1]);self.assertNotIn(1,a.values)
        self.assertEqual(a.reasons[1],"ACQUIRING")
    def test_head_motion_rejected(self):
        a=FacialActivity(10);f=observation()
        a.update(0,{1:f},[1])
        a.update(1,{1:replace(f,yaw=7)},[1])
        a.update(2,{1:replace(f,yaw=15)},[1])
        self.assertNotIn(1,a.values);self.assertEqual(a.reasons[1],"HEAD MOTION")
        self.assertEqual(quality(replace(f,pitch=None)),"ANGLE N/A")
    def test_new_slot_does_not_reuse_history(self):
        a=FacialActivity(10);f=observation()
        for i in range(3):a.update(i,{1:f},[1])
        self.assertIn(1,a.values)
        a.update(3,{8:f},[8])
        self.assertNotIn(1,a.history);self.assertNotIn(8,a.values)

if __name__=="__main__":unittest.main()
