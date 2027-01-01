import unittest
import multiprocessing as mp
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
import numpy as np
import json
from expression import normalize_scores,similarity,DEST,points_for_face,FairPicker,visible_results,expression_worker
from shared import Slot,FrameRing,Stats,encode_json


def face(id=1,status="ok"):
    return dict(track_id=id,mesh_status=status,box=[.25,.2,.75,.8],
                points=[[.4,.4,.9],[.6,.4,.9],[.5,.5,.9],[.43,.62,.9],[.57,.62,.9]])


class ExpressionTests(unittest.TestCase):
    def test_score_contract(self):
        p,mode=normalize_scores([0,0,0,0,10,0,0])
        self.assertEqual(mode,"logits");self.assertGreater(p[4],.99)
        self.assertAlmostEqual(sum(p),1,places=4)
        p,mode=normalize_scores([.1,.1,.1,.1,.4,.1,.1])
        self.assertEqual(mode,"probabilities");self.assertEqual(p[4],.4)
        with self.assertRaises(ValueError):normalize_scores([1,2])
        with self.assertRaises(ValueError):normalize_scores([float("nan")]*7)
        with self.assertRaises(ValueError):normalize_scores([3]*7,"probabilities")

    def test_landmark_alignment(self):
        src=DEST*2+[30,20]
        mat,err=similarity(src)
        np.testing.assert_allclose(src@mat[:,:2].T+mat[:,2],DEST,atol=1e-4)
        self.assertLess(err,1e-4)
        with self.assertRaises(ValueError):similarity(np.ones((5,2)))

    def test_quality_gate(self):
        self.assertIsNotNone(points_for_face(face(),3840,2160,96))
        self.assertIsNone(points_for_face(face(status="below_presence"),3840,2160,96))
        self.assertIsNone(points_for_face(face(),100,100,96))
        f=face();f["points"][0][2]=0
        self.assertIsNone(points_for_face(f,3840,2160,96))

    def test_fairness_and_expiration(self):
        picker=FairPicker()
        eligible=[(face(1),None),(face(2),None),(face(3),None)]
        self.assertEqual([picker.choose(eligible,t)[0]["track_id"] for t in range(6)],[1,2,3,1,2,3])
        v={1:{"sensor_ns":1_000_000_000},2:{"sensor_ns":2_000_000_000},3:{"sensor_ns":3_000_000_000}}
        self.assertEqual(set(visible_results(v,[face(1),face(2)],4_000_000_000)),{2})

    def test_idle_heartbeat_is_not_inference(self):
        s=Stats(mp.get_context("spawn"))
        s.touch()
        self.assertEqual(s.snapshot()["count"],0);self.assertIsNotNone(s.snapshot()["age_s"])

    def test_worker_exact_frame_and_expiry(self):
        for expired in (False,True):
            ctx=mp.get_context("spawn")
            w,h=384,216;size=w*h*3//2
            main=FrameRing(ctx,size,3)
            main.put(1,100,bytes([77])*size)
            main.put(2,200,bytes([88])*size)
            pred=Slot(ctx,8192)
            ts=100 if not expired else 101
            pred.put(1,ts,encode_json(dict(frame_id=1,sensor_ns=ts,faces=[face()])))
            stats=Stats(ctx)
            stop=MagicMock();stop.is_set.side_effect=[False,True]
            target=MagicMock()
            net=MagicMock();net.forward.return_value=np.array([[0,0,0,1,5,0,0]])
            cv=MagicMock();cv.dnn.readNetFromONNX.return_value=net
            cfg=SimpleNamespace(width=w,height=h,expression_model="mock",expression_fps=3,
                                expression_min_px=48,expression_score_mode="auto")
            def prep(cv,crop,roi,xy):
                self.assertTrue((crop[0]==77).all())
                return np.zeros((1,3,112,112),np.float32)
            with patch("expression.configure_opencv",return_value=cv),patch("expression.verify_model"),patch("expression.prepare_input",side_effect=prep):
                expression_worker(cfg,stop,main,pred,target,stats)
            d=json.loads(target.put.call_args.args[2])
            self.assertEqual(d["state"],"running")
            if expired:
                net.forward.assert_not_called();self.assertEqual(d["counts"]["expired"],1)
                self.assertEqual(d["results"],{})
            else:
                net.forward.assert_called_once_with("label")
                self.assertEqual(d["results"]["1"]["sensor_ns"],100)
                self.assertEqual(d["counts"]["classified"],1)


if __name__=="__main__":unittest.main()
