import unittest
import numpy as np
from activity import FaceTracker,normalized_features,FEATURES,ANCHORS,HISTORY_NS


def face(box=(.2,.2,.5,.6),mesh=True,change=0,transform=None):
    f=dict(box=list(box),score=.9,mesh_status="ok" if mesh else "small")
    if not mesh:return f
    # Build a synthetic face in pixel space, not a real face or model result.
    pts=np.tile([340.,240.],(468,1))
    pts[33]=[300,240];pts[263]=[400,240]
    for i,index in enumerate(FEATURES):pts[index]=[320+i%8*8,220+i//8*12+change]
    if transform is not None:pts=transform(pts)
    f["mesh"]=np.column_stack((pts/np.array([800,600]),np.zeros(468))).tolist()
    f["geometry"]=dict(eye_opening_a=.2,eye_opening_b=.24,mouth_opening=.12)
    return f


class ActivityTests(unittest.TestCase):
    def test_order_independent_tracks_and_motion(self):
        tr=FaceTracker(800,600)
        a,b=tr.update([face(),face((.65,.2,.95,.6))],1_000_000_000)
        c,d=tr.update([face((.65,.2,.95,.6)),face(change=2)],1_100_000_000)
        self.assertEqual((a["track_id"],b["track_id"]),(d["track_id"],c["track_id"]))
        self.assertAlmostEqual(d["activity"]["motion_pct_eye_distance_s"],20.)
        self.assertEqual(d["activity"]["eye_opening_pct"],22.)
        self.assertEqual(d["activity"]["mouth_opening_pct"],12.)

    def test_normalization_similarity_invariant(self):
        f=face()
        angle=.23;rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        g=face(transform=lambda p:((p-[350,240])@rot)*1.2+[370,250])
        np.testing.assert_allclose(normalized_features(f,800,600),normalized_features(g,800,600),atol=1e-12)

    def test_missing_breaks_motion_and_expiry_restarts_id(self):
        tr=FaceTracker(800,600)
        a=tr.update([face()],1_000_000_000)[0]
        tr.update([],1_100_000_000)
        b=tr.update([face(change=20)],1_200_000_000)[0]
        self.assertEqual(a["track_id"],b["track_id"])
        self.assertIsNone(b["activity"]["motion_pct_eye_distance_s"])
        self.assertTrue(any(row[1] is None for row in b["activity"]["history"]))
        c=tr.update([face()],1_800_000_000)[0]
        self.assertNotEqual(c["track_id"],a["track_id"])

    def test_ambiguous_match_retires_old_history(self):
        tr=FaceTracker(800,600)
        old=tr.update([face((.2,.2,.5,.6)),face((.22,.2,.52,.6))],1_000_000_000)
        new=tr.update([face((.21,.2,.51,.6))],1_100_000_000)[0]
        self.assertNotIn(new["track_id"],[a["track_id"] for a in old])
        self.assertIsNone(new["activity"]["motion_pct_eye_distance_s"])

    def test_invalid_mesh_and_bounded_history(self):
        tr=FaceTracker(800,600)
        ts=1_000_000_000
        for i in range(180):
            f=tr.update([face(mesh=i%5!=0)],ts+i*100_000_000)[0]
            self.assertLessEqual(len(f["activity"]["history"]),64)
            self.assertTrue(all(0<=r[0]<=HISTORY_NS/1e6 for r in f["activity"]["history"]))
            if i%5==0:
                self.assertIsNone(f["activity"]["motion_pct_eye_distance_s"])
                self.assertIsNone(f["activity"]["eye_opening_pct"])

    def test_sensor_clock_reset(self):
        tr=FaceTracker(800,600)
        a=tr.update([face()],1_000_000_000)[0]
        b=tr.update([face()],100)[0]
        self.assertNotEqual(a["track_id"],b["track_id"])
        self.assertIsNone(b["activity"]["motion_pct_eye_distance_s"])


if __name__=="__main__":unittest.main()
