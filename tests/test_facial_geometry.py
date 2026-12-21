import sys,unittest
from pathlib import Path
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.face import FaceObservation
from microvision.facial_geometry import FacialGeometry,measure,synthetic_layout

def sample(idx=0,subject=1):
    p=np.tile([100.,100.],(106,1))
    p=synthetic_layout(p,100,100,idx,subject)
    return FaceObservation((60,60,140,145),p,np.ones(106),.99,106,0.,0.,0.)

class GeometryTests(unittest.TestCase):
    def test_scale_roll_translation_invariance(self):
        f=sample();a,_=measure(f)
        angle=.17;r=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        b,_=measure(replace(f,points=(f.points@r.T)*1.4+[15,35],box=(50,50,230,230)))
        self.assertEqual(set(a),set(b))
        for k in a:self.assertAlmostEqual(a[k],b[k],places=6)

    def test_gates_and_partial_regions(self):
        f=sample()
        self.assertEqual(measure(None)[0],{})
        self.assertEqual(measure(replace(f,box=(0,0,30,30)))[0],{})
        self.assertEqual(measure(replace(f,yaw=40))[0],{})
        scores=f.scores.copy();scores[66]=0
        self.assertEqual(measure(replace(f,scores=scores))[0],{})
        scores=f.scores.copy();scores[98]=0
        m,_=measure(replace(f,scores=scores))
        self.assertNotIn("mouth_gap",m);self.assertIn("brow_height",m)

    def test_brow_reference_and_reset(self):
        g=FacialGeometry(6);f=sample()
        g.update(0,{1:f},[1])
        self.assertIn("lip_lift",g.values[1]);self.assertNotIn("brow_up_delta",g.values[1])
        for i in (1,2):g.update(i,{1:f},[1])
        self.assertAlmostEqual(g.values[1]["brow_up_delta"],0)
        q=f.points.copy();q[[35,44],1]-=2;q[37,0]+=2;q[42,0]-=2
        changed=replace(f,points=q)
        for i in (3,4,5):g.update(i,{1:changed},[1])
        self.assertGreater(g.values[1]["brow_up_delta"],4)
        self.assertGreater(g.values[1]["brow_in_delta"],4)
        self.assertIn("BROW UP",g.signals[1])
        g.update(6,{},[1])
        self.assertNotIn(1,g.values);self.assertNotIn(1,g.signals)
        g.update(7,{1:changed},[1])
        self.assertNotIn("brow_up_delta",g.values[1])

    def test_replacement_and_head_change_reset_reference(self):
        g=FacialGeometry(6);f=sample()
        for i in range(3):g.update(i,{1:f},[1])
        self.assertIn(1,g.reference)
        g.update(3,{1:replace(f,yaw=15)},[1])
        self.assertNotIn("brow_up_delta",g.values[1])
        g.update(4,{2:f},[2])
        self.assertNotIn(1,g.reference)
        self.assertNotIn("brow_up_delta",g.values[2])

    def test_unreliable_mouth_order_rejected(self):
        f=sample();p=f.points.copy();p[102]=p[98]-[0,12]
        m,_=measure(replace(f,points=p))
        self.assertNotIn("mouth_gap",m)
        self.assertNotIn("lip_lift",m)
