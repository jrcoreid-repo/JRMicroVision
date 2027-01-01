import json
import multiprocessing as mp
import struct
import tempfile
from pathlib import Path
import unittest
import numpy as np
from shared import Slot, FrameRing
from server import Cache,packet,EthernetTraffic
from inference import decode_pose,decode_face,suppress,add_mesh,Profiler
from mesh import square_roi,copy_yuv_crops,decode_mesh


class TestEdge(unittest.TestCase):
    def test_ethernet_rate_uses_monotonic_elapsed_bytes_and_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"statistics").mkdir()
            def counters(rx,tx,carrier=1):
                (root/"carrier").write_text(str(carrier))
                (root/"statistics/rx_bytes").write_text(str(rx))
                (root/"statistics/tx_bytes").write_text(str(tx))
            at=[10.]
            sampler=EthernetTraffic(root,clock=lambda:at[0])
            counters(100,200)
            self.assertEqual(sampler.sample()["reason"],"warming_up")
            at[0]=12.;counters(250100,2250200)
            value=sampler.sample()
            self.assertTrue(value["available"])
            self.assertEqual((value["rx_bps"],value["tx_bps"],value["total_bps"]),(1000000,9000000,10000000))
            at[0]=13.
            self.assertEqual(sampler.sample()["total_bps"],0)
            at[0]=14.;counters(0,0)
            self.assertEqual(sampler.sample()["reason"],"counter_reset_or_gap")
            at[0]=15.;counters(100,100,carrier=0)
            self.assertEqual(sampler.sample()["reason"],"link_down")
            self.assertEqual(EthernetTraffic(root,mock=True).sample()["reason"],"mock")
            counters(100,100);at[0]=16.
            self.assertEqual(sampler.sample()["reason"],"warming_up")
            at[0]=30.
            self.assertEqual(sampler.sample()["reason"],"counter_reset_or_gap")
            (root/"statistics/tx_bytes").unlink()
            self.assertEqual(sampler.sample()["reason"],"unavailable")

    def test_latest_slot(self):
        s=Slot(mp.get_context("spawn"),10)
        self.assertIsNone(s.get())
        s.put(1,123,b"first")
        s.put(3,456,b"next")
        self.assertEqual(s.get(1),(3,456,b"next"))
        self.assertIsNone(s.get(3))
        with self.assertRaises(ValueError): s.put(4,0,b"x"*11)

    def test_pair_never_mismatches(self):
        cache=Cache()
        cache.add_preview((1,100,b"a"))
        cache.add_preview((2,200,b"b"))
        cache.add_result((1,100,b'{"frame_id":1,"sensor_ns":100,"poses":[]}'))
        self.assertEqual(cache.pick(0,False,True)[0][0],1)
        cache.add_result((3,300,b'{"frame_id":3,"sensor_ns":300,"poses":[]}'))
        self.assertEqual(cache.pick(0,False,True)[0][0],1)
        cache.add_preview((3,300,b"c"))
        frame,analysis=cache.pick(1,False,True)
        self.assertEqual(frame[0],analysis["frame_id"])
        encoded=packet(frame,analysis)
        n=struct.unpack_from("<I",encoded)[0]
        self.assertEqual(json.loads(encoded[4:4+n])["frame_id"],3)
        self.assertEqual(encoded[4+n:],b"c")

    def test_nms(self):
        self.assertEqual(suppress(np.array([[0,0,1,1],[0,0,1,1]]),np.array([.9,.8])),[0])

    def test_pose_one_detection(self):
        out={}
        for n,b,s,k in [(80,43,44,45),(40,57,58,59),(20,70,71,72)]:
            for idx,c in [(b,64),(s,1),(k,51)]:
                out[f"yolov8s_pose/conv{idx}"]=np.zeros((1,n,n,c),np.float32)
        out["yolov8s_pose/conv44"][0,40,40,0]=.9
        result=decode_pose(out,(1280,720,640,360,0,140))
        self.assertEqual(len(result),1)
        self.assertEqual(len(result[0]["points"]),17)
        self.assertAlmostEqual(result[0]["points"][0][0],.5,places=4)
        self.assertAlmostEqual(result[0]["points"][0][1],.5,places=4)

    def test_face_one_detection(self):
        out={}
        for n,b,s,k in [(80,43,42,44),(40,50,49,51),(20,56,55,57)]:
            for idx,c in [(b,8),(s,2),(k,20)]:
                out[f"scrfd_2_5g/conv{idx}"]=np.zeros((1,n,n,c),np.float32)
        out["scrfd_2_5g/conv42"][0,40,40,1]=.9
        out["scrfd_2_5g/conv43"][0,40,40,4:]=2
        result=decode_face(out,(1280,720,640,360,0,140))
        self.assertEqual(len(result),1)
        self.assertEqual(len(result[0]["points"]),5)
        self.assertAlmostEqual(result[0]["points"][0][0],.5,places=4)

    def test_exact_ring_and_expiry(self):
        ring=FrameRing(mp.get_context("spawn"),24,3)
        for i in range(1,4):
            ring.put(i,i*100,bytes([i])*24)
        self.assertEqual(ring.get(1),(3,300,bytes([3])*24))
        self.assertEqual(ring.read_exact(1,100,bytes),bytes([1])*24)
        self.assertIsNone(ring.read_exact(1,101,bytes))
        ring.put(4,400,bytes([4])*24)
        self.assertIsNone(ring.read_exact(1,100,bytes))
        self.assertEqual(ring.read_exact(4,400,bytes),bytes([4])*24)

    def test_i420_crop_and_padding(self):
        y=np.arange(48,dtype=np.uint8).reshape(6,8)
        u=np.arange(12,dtype=np.uint8).reshape(3,4)+50
        v=u+50
        src=np.concatenate([y.ravel(),u.ravel(),v.ravel()])
        crop,pads=copy_yuv_crops(memoryview(src),8,6,[(2,2,4)])[0]
        expected=np.concatenate([y[2:6,2:6].ravel(),u[1:3,1:3].ravel(),v[1:3,1:3].ravel()])
        np.testing.assert_array_equal(crop.ravel(),expected)
        self.assertEqual(pads,(0,0,0,0))
        crop,pads=copy_yuv_crops(memoryview(src),8,6,[(-2,-2,6)])[0]
        self.assertEqual(pads,(2,2,0,0))
        self.assertEqual(crop.shape,(6,4))

    def test_mesh_decode_exact_geometry(self):
        raw=np.tile([96,96,-24],468).astype(np.float32)
        out={"face_landmarks_lite/conv22":raw.reshape(1,1,1,1404),
             "face_landmarks_lite/conv25":np.array([.9])}
        roi=(0,0,192)
        m=decode_mesh(out,roi,384,216)
        self.assertEqual(m["mesh_status"],"ok")
        self.assertEqual(len(m["mesh"]),468)
        self.assertAlmostEqual(m["mesh"][0][0],.25,places=5)
        self.assertAlmostEqual(m["mesh"][0][1],96/216,places=5)
        self.assertAlmostEqual(m["mesh"][0][2],-.125,places=5)
        out["face_landmarks_lite/conv25"]=np.array([.1])
        self.assertNotIn("mesh",decode_mesh(out,roi,384,216))
        out["face_landmarks_lite/conv25"]=np.array([3])
        with self.assertRaises(ValueError): decode_mesh(out,roi,384,216)

    def test_square_roi_even_and_boundary(self):
        x,y,side=square_roi([0,0,.2,.2],384,216)
        self.assertEqual((x%2,y%2,side%2),(0,0,0))
        self.assertLess(x,0)
        self.assertGreaterEqual(side,77)

    def test_mesh_budget_and_expired(self):
        from types import SimpleNamespace
        cfg=SimpleNamespace(width=384,height=216,mesh_min_px=48,mesh_max_faces=1,
                            mesh_margin=1.35,mesh_presence=.5,mesh_preprocess="yuv")
        ring=FrameRing(mp.get_context("spawn"),384*216*3//2,2)
        faces=[{"box":[0,0,.05,.05]},{"box":[.1,.1,.5,.5]},{"box":[.5,.5,.9,.8]}]
        counts=add_mesh(cfg,None,None,ring,5,500,faces,{})
        self.assertEqual(counts["skipped_small"],1)
        self.assertEqual(counts["skipped_budget"],1)
        self.assertEqual(counts["skipped_expired"],1)
        self.assertEqual([f["mesh_status"] for f in faces],["small","expired","budget"])

    def test_mesh_pipeline_synthetic_model(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        cfg=SimpleNamespace(width=384,height=216,mesh_min_px=48,mesh_max_faces=2,
                            mesh_margin=1.35,mesh_presence=.5,mesh_preprocess="yuv")
        ring=FrameRing(mp.get_context("spawn"),384*216*3//2,3)
        ring.put(1,100,bytes([88])*(384*216*3//2))
        ring.put(2,200,bytes([99])*(384*216*3//2))
        faces=[{"box":[.1,.1,.5,.6]}]
        def mock_preprocess(cv2,crop,mode,detail=None):
            self.assertEqual(mode,"yuv")
            self.assertTrue((crop[0]==88).all(),"must use exact matching frame")
            return np.zeros((192,192,3),dtype=np.uint8)
        def model(rgb):
            self.assertEqual(rgb.shape,(192,192,3))
            return {"face_landmarks_lite/conv22":np.tile([96,96,0],468),
                    "face_landmarks_lite/conv25":np.array([.95])}
        with patch("inference.preprocess_crop",side_effect=mock_preprocess):
            counts=add_mesh(cfg,None,model,ring,1,100,faces,{})
        self.assertEqual((counts["attempted"],counts["accepted"]),(1,1))
        self.assertEqual(len(faces[0]["mesh"]),468)

    def test_matches_sensor_timestamp(self):
        cache=Cache()
        cache.add_preview((1,100,b"a"))
        cache.add_result((1,101,b'{"frame_id":1,"sensor_ns":101}'))
        self.assertIsNone(cache.pair)
        with self.assertRaises(ValueError):
            cache.add_result((2,200,b'{"frame_id":1,"sensor_ns":200}'))

    def test_profiler_bounded(self):
        p=Profiler()
        for i in range(150): p.update({"total":float(i)})
        self.assertEqual(len(p.history["total"]),120)
        p.refreshed=0
        d=p.update({"total":150.})
        self.assertEqual(d["total"]["samples"],120)
        self.assertGreater(d["total"]["p95"],d["total"]["mean"])

if __name__=="__main__": unittest.main()
