import json
import multiprocessing as mp
import struct
import unittest
import numpy as np
from shared import Slot
from server import Cache,packet
from inference import decode_pose,decode_face,suppress


class TestEdge(unittest.TestCase):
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
        cache.add_result((1,100,b'{"frame_id":1,"poses":[]}'))
        self.assertEqual(cache.pick(0,False,True)[0][0],1)
        cache.add_result((3,300,b'{"frame_id":3,"poses":[]}'))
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

if __name__=="__main__": unittest.main()
