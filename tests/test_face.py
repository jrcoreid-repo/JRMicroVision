import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.face import head_roi,candidate_from_yunet,estimate_angles,TEMPLATE,FaceBackend,box_iou

def track(id_=1,dx=0):
    p=np.zeros((17,2),float)
    p[:7]=[[120,100],[108,90],[132,90],[99,98],[141,98],[80,160],[160,160]]
    p[:,0]+=dx
    return SimpleNamespace(id=id_,detection=SimpleNamespace(points=p,scores=np.r_[np.ones(7),np.zeros(10)]))

class TestFace(unittest.TestCase):
    def test_roi_clipped_and_no_head(self):
        data=head_roi(track(dx=-118),(200,200,3))
        self.assertIsNotNone(data)
        b,a=data
        self.assertEqual(b[0],0)
        self.assertLessEqual(b[2],200)
        t=track();t.detection.scores[:3]=0
        self.assertIsNotNone(head_roi(t,(200,200,3)))  # ears anchor fallback
        t.detection.scores[:5]=0
        self.assertIsNone(head_roi(t,(200,200,3)))
    def test_candidate_matching(self):
        r=np.array([80,80,160,160,110,130,210,130,160,160,125,200,195,200,.9])
        c=candidate_from_yunet(r,(0,0,320,320),np.array([160,160]),28,(320,320,3))
        self.assertIsNotNone(c)
        self.assertEqual(c[1],(80,80,240,240))
        self.assertIsNone(candidate_from_yunet(r,(0,0,320,320),np.array([20,20]),28,(320,320,3)))
        self.assertIsNone(candidate_from_yunet(r,(0,0,32,32),np.array([16,16]),28,(320,320,3)))
    def test_pnp_synthetic_neutral(self):
        k=np.array([[1280,0,640],[0,1280,360],[0,0,1]],float)
        p,_=cv2.projectPoints(TEMPLATE,np.zeros(3),np.array([0.,0.,1400.]),k,None)
        yaw,pitch,roll=estimate_angles(p.reshape(5,2),(720,1280,3))
        self.assertAlmostEqual(yaw,0,delta=1)
        self.assertAlmostEqual(pitch,0,delta=1)
        self.assertAlmostEqual(roll,0,delta=1)
        self.assertEqual(estimate_angles(np.zeros((5,2)),(720,1280,3)),(None,None,None))
    def test_short_spatial_hint_when_head_points_missing(self):
        face=FaceBackend.__new__(FaceBackend)
        face.threshold=.45;face.min_face_px=28;face.hint_frames=4;face.hints={}
        class Detector:
            def detect(self,im):
                return 1,np.array([[75,65,170,185,115,110,205,110,160,152,128,200,192,200,.97]])
        def model(im,boxes):
            x1,y1,x2,y2=boxes[0]
            return np.tile([(x1+x2)/2,(y1+y2)/2],(1,106,1)),np.ones((1,106))
        face.det=Detector();face.model=model
        f=np.zeros((260,260,3),np.uint8)
        self.assertIn(1,face.infer(f,[track(1)],.35,frame_index=0))
        t=track(1);t.detection.scores[:5]=0
        self.assertIn(1,face.infer(f,[t],.35,frame_index=1))
        self.assertEqual(face.infer(f,[t],.35,frame_index=10),{})
    def test_duplicate_face_not_assigned_twice(self):
        # Model/detector doubles on synthetic pixels: no ONNX inference.
        face=FaceBackend.__new__(FaceBackend);face.threshold=.45;face.min_face_px=28
        class Detector:
            def detect(self,im):
                return 1,np.array([[75,65,170,185,115,110,205,110,160,152,128,200,192,200,.97]])
        def model(im,boxes):
            x1,y1,x2,y2=boxes[0]
            points=np.tile([(x1+x2)/2,(y1+y2)/2],(1,106,1))
            scores=np.ones((1,106))
            return points,scores
        face.det=Detector();face.model=model
        f=np.zeros((260,260,3),np.uint8)
        result=face.infer(f,[track(1),track(2)],.35)
        self.assertEqual(len(result),1)
        self.assertEqual(next(iter(result.values())).count,106)
        self.assertEqual(face.infer(f,[],.35),{})
        self.assertEqual(box_iou((0,0,10,10),(0,0,10,10)),1)
if __name__=="__main__":unittest.main()
