import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.metrics import MotionCorrelation

def t(i,m):
    return SimpleNamespace(id=i,motion=m)

class TestCorrelation(unittest.TestCase):
    def test_correlated(self):
        c=MotionCorrelation(10,seconds=3,min_seconds=.5)
        for f in range(8):
            value,pairs=c.update(f,[t(1,f),t(2,f*2+1)])
        self.assertAlmostEqual(value,1)
        self.assertEqual(pairs,1)

    def test_negative(self):
        c=MotionCorrelation(10,seconds=3,min_seconds=.5)
        for f in range(8):
            value,pairs=c.update(f,[t(1,f),t(2,10-f)])
        self.assertAlmostEqual(value,-1)

    def test_constant_and_missing(self):
        c=MotionCorrelation(10,min_seconds=.5)
        for f in range(10):
            value,pairs=c.update(f,[t(1,0),t(2,None),t(3,f)])
        self.assertIsNone(value)
        self.assertEqual(pairs,0)

    def test_expired_tracks(self):
        c=MotionCorrelation(10,seconds=1,min_seconds=.3)
        for f in range(7):
            c.update(f,[t(1,f),t(2,f)])
        value,pairs=c.update(20,[t(3,1)])
        self.assertIsNone(value)
        self.assertNotIn(1,c.series)

if __name__=="__main__":
    unittest.main()
