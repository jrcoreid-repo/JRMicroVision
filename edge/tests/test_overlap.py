"""Synthetic model scheduling tests; hardware owners never cross threads."""
import threading
import unittest
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch
from copy import deepcopy
import numpy as np
from shared import FrameRing
from inference import run_models


class TestOverlap(unittest.TestCase):
    def setUp(self):
        self.cfg=SimpleNamespace(width=384,height=216,mesh_min_px=48,mesh_max_faces=2,
            mesh_margin=1.35,mesh_presence=.5,mesh_preprocess="staged",
            pose_threshold=.35,face_threshold=.5)
        self.ring=FrameRing(mp.get_context("spawn"),384*216*3//2,3)
        self.ring.put(1,100,bytes([88])*(384*216*3//2))
        self.ring.put(2,200,bytes([99])*(384*216*3//2))
        self.faces=[{"box":[.1,.1,.45,.65]},{"box":[.5,.1,.9,.7]}]
        self.rgb=np.zeros((640,640,3),np.uint8)
        self.geo=(384,216,640,360,0,140)

    def test_overlap_actual_concurrency_and_owner_order(self):
        owner=threading.get_ident()
        calls=[]
        # Both crop threads and the pose owner must reach the barrier.
        # If preprocessing does not overlap pose, this would time out.
        barrier=threading.Barrier(3)
        thread_ids=set()
        lock=threading.Lock()
        def preprocessor(cv2,crop,mode,detail):
            self.assertNotEqual(threading.get_ident(),owner)
            self.assertTrue((crop[0]==88).all())
            with lock: thread_ids.add(threading.get_ident())
            barrier.wait(timeout=3)
            detail["mesh_color"]=.01
            return np.zeros((192,192,3),np.uint8)
        def face(rgb):
            self.assertEqual(threading.get_ident(),owner)
            calls.append("face"); return {}
        def pose(rgb):
            self.assertEqual(threading.get_ident(),owner)
            calls.append("pose")
            barrier.wait(timeout=3)
            return {}
        def mesh(rgb):
            self.assertEqual(threading.get_ident(),owner)
            self.assertEqual(rgb.shape,(192,192,3))
            calls.append("mesh")
            return {"face_landmarks_lite/conv22":np.tile([96,96,0],468),
                    "face_landmarks_lite/conv25":np.array([.9])}
        timings={}
        with patch("inference.decode_face",return_value=deepcopy(self.faces)), \
             patch("inference.decode_pose",return_value=[]), \
             patch("inference.preprocess_crop",side_effect=preprocessor), \
             ThreadPoolExecutor(max_workers=2) as pool:
            poses,faces,counts=run_models(self.cfg,None,pose,face,mesh,self.ring,1,100,
                                         self.rgb,self.geo,timings,pool)
        self.assertEqual(calls,["face","pose","mesh","mesh"])
        self.assertEqual(len(thread_ids),2)
        self.assertEqual(counts["accepted"],2)
        self.assertEqual(len(faces[0]["mesh"]),468)
        self.assertEqual(len(faces[1]["mesh"]),468)
        self.assertIn("mesh_prepare_wait",timings)
        self.assertAlmostEqual(timings["mesh_color"],.02)
        self.assertGreaterEqual(counts["ready_at_pose_end"],0)

    def test_serial_order_and_equal_geometry(self):
        owner=threading.get_ident()
        calls=[]
        def prepare(cv2,crop,mode,detail):
            self.assertTrue((crop[0]==88).all())
            return np.zeros((192,192,3),np.uint8)
        def pose(rgb):
            self.assertEqual(threading.get_ident(),owner);calls.append("pose");return {}
        def face(rgb):
            self.assertEqual(threading.get_ident(),owner);calls.append("face");return {}
        def mesh(rgb):
            self.assertEqual(threading.get_ident(),owner);calls.append("mesh")
            return {"face_landmarks_lite/conv22":np.tile([96,96,0],468),
                    "face_landmarks_lite/conv25":np.array([.9])}
        with patch("inference.decode_pose",return_value=[]), \
             patch("inference.preprocess_crop",side_effect=prepare):
            with patch("inference.decode_face",return_value=deepcopy(self.faces)):
                a=run_models(self.cfg,None,pose,face,mesh,self.ring,1,100,self.rgb,self.geo,{})
            self.assertEqual(calls,["pose","face","mesh","mesh"])
            calls.clear()
            with patch("inference.decode_face",return_value=deepcopy(self.faces)), \
                 ThreadPoolExecutor(max_workers=1) as pool:
                b=run_models(self.cfg,None,pose,face,mesh,self.ring,1,100,self.rgb,self.geo,{},pool)
            self.assertEqual(calls,["face","pose","mesh","mesh"])
        self.assertEqual(a[0],b[0])
        self.assertEqual(a[1],b[1])
        self.assertEqual(a[2]["accepted"],b[2]["accepted"])

    def test_expired_frame_runs_no_mesh_tasks(self):
        class NoSubmit:
            def submit(self,*args): raise AssertionError("expired frame submitted")
        def unexpected(*args): raise AssertionError("mesh inference on expired frame")
        with patch("inference.decode_face",return_value=deepcopy(self.faces)), \
             patch("inference.decode_pose",return_value=[]):
            _,_,counts=run_models(self.cfg,None,lambda rgb:{},lambda rgb:{},unexpected,
                                  self.ring,9,900,self.rgb,self.geo,{},NoSubmit())
        self.assertEqual(counts["attempted"],0)
        self.assertEqual(counts["skipped_expired"],2)


if __name__=="__main__": unittest.main()
