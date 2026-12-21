import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.individual import IndividualHistory
from microvision.telemetry import ResourceSampler

def track(i,m):
    return SimpleNamespace(id=i,motion=m,detection=SimpleNamespace(scores=np.ones(17),confidence=.8))

class TestIndividual(unittest.TestCase):
    def test_separate_history(self):
        h=IndividualHistory(5)
        h.update(0,[track(1,.2),track(2,.8)],{},.35)
        h.update(1,[track(2,.6)],{2:{"roll":10}},.35)
        self.assertEqual(h.get(1),[.2,None])
        self.assertEqual(h.get(2),[.8,.6])
        rows=list(h.rows())
        self.assertEqual(rows[0]["observed_frames"],1)
        self.assertAlmostEqual(rows[1]["median_relative_pose_motion_per_s"],.7)
        self.assertEqual(rows[1]["head_roll_available_frames"],1)
    def test_no_group_or_fake_gpu(self):
        sampler=ResourceSampler(interval=.1,gpu=False).start()
        self.assertIsNone(sampler.latest()["gpu_util_pct"])
        sampler.close()
        self.assertIsNone(sampler.summary()["peak_vram_mib"])

if __name__=="__main__":unittest.main()
