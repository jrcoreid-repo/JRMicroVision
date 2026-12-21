import sys, unittest, threading
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.parallel import CropWorkers, OrderedVideoWriter
from microvision.overlay import font,txt

class TestParallel(unittest.TestCase):
    def test_parallel_results_keep_order_and_isolate_wrapper(self):
        barrier=threading.Barrier(4)
        class Model:
            def __init__(self):self.calls=0
            def __call__(self,image,boxes):
                self.calls+=1
                barrier.wait(timeout=3)
                return np.array([[[boxes[0][0],1]]]),np.ones((1,1))
        model=Model();p=CropWorkers(4)
        try:
            pts,s=p.infer(model,np.zeros((8,8,3)),[[i,0,i+1,1] for i in range(4)])
            self.assertEqual(pts[:,0,0].tolist(),[0,1,2,3])
            self.assertEqual(model.calls,0)
            self.assertEqual(s.shape,(4,1))
        finally:p.close()

    def test_empty_crops_rejected(self):
        p=CropWorkers(1)
        try:self.assertRaises(ValueError,p.infer,None,None,[])
        finally:p.close()

    def test_async_writer_no_drop_and_order(self):
        class Writer:
            def __init__(self):self.frames=[];self.closed=False
            def write(self,x):self.frames.append(x)
            def release(self):self.closed=True
        w=Writer();p=OrderedVideoWriter(w,2)
        for i in range(20):p.write(i)
        p.release()
        self.assertEqual(w.frames,list(range(20)))
        self.assertTrue(w.closed)
        self.assertEqual(len(p.encode_ms),20)

    def test_writer_error_not_silent(self):
        class Writer:
            def write(self,x):raise ValueError("encoding")
            def release(self):pass
        w=OrderedVideoWriter(Writer(),1)
        try:w.write(0)
        except RuntimeError:pass
        self.assertRaises(RuntimeError,w.release)

    def test_cached_text_matches_direct_render(self):
        a=Image.new("RGBA",(200,80));b=a.copy()
        for v,pos,size,bold in [("POSE / 100%",(8,8),13,True),("±4.2°",(8,35),12,False)]:
            ImageDraw.Draw(a).text(pos,v,font=font(size,bold),fill=(110,220,250,255))
            txt(ImageDraw.Draw(b),pos,v,size,(110,220,250),bold)
        np.testing.assert_array_equal(np.asarray(a),np.asarray(b))

    def test_person_pose_workers_preserve_subject_mapping(self):
        from microvision.person_first import PersonFirstBackend,BoxDetection,BoxTrack
        e=PersonFirstBackend.__new__(PersonFirstBackend)
        e.threshold=.35;e.workers=CropWorkers(4)
        def pose(image,boxes):
            return np.array([np.tile([(b[0]+b[2])/2,(b[1]+b[3])/2],(17,1)) for b in boxes]),np.ones((len(boxes),17))
        e.pose_model=pose
        crop_tracks=[BoxTrack(i,BoxDetection(np.array([i*40,10,i*40+30,100],float)),0,np.zeros(2)) for i in (4,2,8,1)]
        try:
            results=e.pose(np.zeros((120,400,3),np.uint8),crop_tracks)
            for t in crop_tracks:self.assertAlmostEqual(results[t.id].points[0,0],t.id*40+15)
        finally:e.workers.close()

    def test_face_parallel_deduplicates_before_landmark_calls(self):
        from microvision.face import FaceBackend
        from types import SimpleNamespace
        e=FaceBackend.__new__(FaceBackend);e.threshold=.45;e.min_face_px=28;e.workers=CropWorkers(4)
        class Detector:
            def detect(self,image):
                return 1,np.array([[75,65,170,185,115,110,205,110,160,152,128,200,192,200,.97]])
        e._det_for_worker=lambda:Detector()
        calls=[]
        def model(image,boxes):
            calls.extend(boxes)
            return np.array([np.tile([(b[0]+b[2])/2,(b[1]+b[3])/2],(106,1)) for b in boxes]),np.ones((len(boxes),106))
        e.model=model
        p=np.zeros((17,2));p[:7]=[[120,100],[108,90],[132,90],[99,98],[141,98],[80,160],[160,160]]
        t=lambda i:SimpleNamespace(id=i,detection=SimpleNamespace(points=p.copy(),scores=np.r_[np.ones(7),np.zeros(10)]))
        try:
            r=e.infer(np.zeros((260,260,3),np.uint8),[t(1),t(2)],.35)
            self.assertEqual(len(r),1);self.assertEqual(len(calls),1)
        finally:e.workers.close()
