"""Synthetic tests for detector geometry, exact frame tiling and pacing."""
import importlib.util
import multiprocessing as mp
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
from detector import letterbox_i420,tile_regions,copy_tiles,restore_tile
from inference import detect_faces,face_diagnostics,next_ai_time
from mesh import i420_allocate,i420_planes
from shared import FrameRing
from test_mesh_preprocess import SpyCV


class DetectorCV(SpyCV):
    def cvtColor(self,image,code):
        self.calls.append(("convert",image.shape,code))
        return np.zeros((image.shape[0]*2//3,image.shape[1],3),np.uint8)


def face(box,score=.9):
    return dict(box=box,score=score,points=[[box[0],box[1],score]]*5)


class TestDetector(unittest.TestCase):
    def test_full_preprocess_geometry(self):
        packed,planes=i420_allocate(1280,720)
        for p in planes: p.fill(128)
        cv=DetectorCV()
        out,geo=letterbox_i420(cv,packed,1280,720)
        self.assertEqual(geo,(1280,720,640,360,0,140))
        self.assertEqual(out.shape,(640,640,3))
        self.assertEqual(cv.calls[-1],("convert",(540,640),cv.COLOR_YUV2RGB_I420))
        self.assertEqual(cv.calls[0],("resize",(720,1280),(640,360),cv.INTER_AREA))
        self.assertTrue((out[:140]==114).all())
        self.assertTrue((out[500:]==114).all())

    def test_tile_planes_geometry_and_coverage(self):
        w,h=40,20
        packed,planes=i420_allocate(w,h)
        for i,p in enumerate(planes): p[:]=np.arange(p.size,dtype=np.uint8).reshape(p.shape)+i
        regions=tile_regions(w,h)
        coverage=np.zeros((h,w),np.uint8)
        for (x,y,tw,th),crop in zip(regions,copy_tiles(packed,w,h,regions)):
            coverage[y:y+th,x:x+tw]+=1
            for i,(a,b) in enumerate(zip(i420_planes(crop,tw,th),planes)):
                f=1 if i==0 else 2
                np.testing.assert_array_equal(a,b[y//f:(y+th)//f,x//f:(x+tw)//f])
        self.assertTrue((coverage>=1).all())
        self.assertGreater(coverage.max(),1)

    def test_restore_tile(self):
        f=restore_tile(face([0,0,1,1]),(40,20,60,30),100,50)
        np.testing.assert_allclose(f["box"],[.4,.4,1,1])
        np.testing.assert_allclose(f["points"][0],[.4,.4,.9])

    def test_tiled_merge_and_exact_frame(self):
        cfg=SimpleNamespace(width=100,height=60,face_grid=2,face_threshold=.5)
        size=100*60*3//2
        ring=FrameRing(mp.get_context("spawn"),size,3)
        ring.put(1,101,bytes([77])*size)
        ring.put(2,102,bytes([99])*size)
        global_face=face([.12,.12,.24,.24],.8)
        local_face=face([.2,.2,.4,.4],.9)
        # first tile maps to global box; second is a different small face
        second=face([.5,.5,.7,.7])
        def prepare(cv,crop,tw,th):
            self.assertTrue((crop==77).all())
            return None,None
        with patch("inference.letterbox_i420",side_effect=prepare), \
             patch("inference.face_stage",side_effect=[[global_face],[local_face],[second],[],[]]) as stage:
            found,d=detect_faces(cfg,None,lambda x:x,ring,1,101,None,None,{})
        self.assertEqual(stage.call_count,5)
        self.assertEqual(len(found),2)
        self.assertEqual(d["global_count"],1)
        self.assertEqual(d["tile_raw_count"],2)
        self.assertEqual(d["tile_calls"],4)
        self.assertEqual(d["merged_count"],2)
        self.assertTrue(all(f["detection_source"]=="tile" for f in found))
        self.assertEqual(face_diagnostics(cfg,found,d)["size_bins"]["under_48"],2)

    def test_expired_tile_fallback(self):
        cfg=SimpleNamespace(width=100,height=60,face_grid=2,face_threshold=.5)
        ring=FrameRing(mp.get_context("spawn"),9000,2)
        with patch("inference.face_stage",return_value=[face([.1,.1,.2,.2])]) as m:
            found,d=detect_faces(cfg,None,lambda x:x,ring,1,101,None,None,{})
        self.assertTrue(d["tile_expired"])
        self.assertEqual(d["tile_calls"],0)
        self.assertEqual(m.call_count,1)
        self.assertEqual(found[0]["detection_source"],"global")

    def test_no_extra_clock_at_camera_rate(self):
        self.assertEqual(next_ai_time(100,15,15),0)
        self.assertAlmostEqual(next_ai_time(100,10,15),100.1)
        self.assertAlmostEqual(next_ai_time(100,15,15,"legacy"),100+1/15)

    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV not installed in dev environment")
    def test_real_uniform_color(self):
        import cv2
        from inference import letterbox
        packed,planes=i420_allocate(1280,720)
        for p,v in zip(planes,(90,100,160)): p.fill(v)
        a,geo=letterbox_i420(cv2,packed,1280,720)
        b,geo2=letterbox(cv2,cv2.cvtColor(packed,cv2.COLOR_YUV2BGR_I420))
        self.assertEqual(geo,geo2)
        np.testing.assert_array_equal(a,b)


if __name__=="__main__": unittest.main()
