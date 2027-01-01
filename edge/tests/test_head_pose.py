import unittest,math
import numpy as np
from head_pose import camera_model,angles_from_rotation,HeadPoseEstimator,MODEL,INDICES

class HeadPoseTests(unittest.TestCase):
    def test_intrinsics_and_signs(self):
        k,d,mode,hfov=camera_model(3840,2160,70)
        self.assertEqual(mode,"approximate");self.assertAlmostEqual(k[0,2],1920)
        a=math.radians(20);r=np.array([[math.cos(a),0,math.sin(a)],[0,1,0],[-math.sin(a),0,math.cos(a)]])
        self.assertAlmostEqual(angles_from_rotation(r)[1],-20)
    def test_projected_synthetic_face(self):
        try:import cv2
        except ImportError:self.skipTest("OpenCV unavailable in this test environment")
        e=HeadPoseEstimator(cv2,3840,2160)
        r=np.array([.16,-.20,.06]);t=np.array([0.,0.,800.])
        points=cv2.projectPoints(MODEL,r,t,e.k,e.dist)[0].reshape(6,2)/[3840,2160]
        mesh=[[0,0,0] for _ in range(468)]
        for i,p in zip(INDICES,points):mesh[i]=[*p,0]
        f=dict(mesh_status="ok",mesh=mesh,box=[.3,.3,.7,.7])
        actual=e.estimate(f,1,100)
        self.assertEqual(actual["status"],"ok",actual)
        expected=angles_from_rotation(cv2.Rodrigues(r)[0])
        for a,k in zip(expected,("pitch_deg","yaw_deg","roll_deg")):self.assertAlmostEqual(actual[k],a,places=1)
        self.assertEqual(len(actual["axes"]),4)
        self.assertEqual(e.estimate(dict(f,box=[.1,.1,.101,.101]),2,200)["status"],"small")
