import sys, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.focus import FocusSelector
from microvision.head import head_observation

def track(i,size=40,points=None,scores=None):
    d=SimpleNamespace(box=np.array([0.,0.,size,size]),confidence=.9,
        points=np.array(points if points is not None else [[10,10],[0,0],[20,20]],dtype=float),
        scores=np.array(scores if scores is not None else [1,1,1],dtype=float))
    return SimpleNamespace(id=i,detection=d)

class TestFocus(unittest.TestCase):
    def test_largest_four_stable(self):
        f=FocusSelector(4,3)
        a=f.update([track(i,i*10) for i in range(1,7)],0)
        self.assertEqual([t.id for t in a],[3,4,5,6])
        b=f.update([track(1,1000)]+[track(i) for i in range(2,7)],1)
        self.assertEqual([t.id for t in b],[3,4,5,6])
    def test_grace_then_replace(self):
        f=FocusSelector(1,2)
        f.update([track(1,100),track(2)],0)
        self.assertEqual(f.update([track(2)],1),[])
        self.assertEqual([t.id for t in f.update([track(2)],3)],[2])
    def test_lock_and_all(self):
        f=FocusSelector(1,1,lock=True)
        f.update([track(1)],0)
        self.assertEqual(f.update([track(2)],99),[])
        self.assertEqual(len(FocusSelector(0).update([track(1),track(2)],0)),2)
    def test_slots_stable_when_missing_and_recovered(self):
        f=FocusSelector(4,3)
        f.update([track(i) for i in range(1,5)],0)
        self.assertEqual(f.slots,[1,2,3,4])
        self.assertEqual([t.id for t in f.update([track(1),track(3),track(4)],1)],[1,3,4])
        self.assertEqual(f.slots,[1,2,3,4])
        f.update([],2)
        self.assertEqual(f.slots,[1,2,3,4])
        f.update([track(i) for i in range(1,5)],3)
        self.assertEqual(f.slots,[1,2,3,4])
    def test_replacement_uses_old_slot_only(self):
        f=FocusSelector(4,2)
        f.update([track(i) for i in range(1,5)],0)
        f.update([track(1),track(3),track(4)],3)
        self.assertEqual(f.slots,[1,2,3,4])
        f.update([track(1),track(3),track(4),track(5)],4)
        self.assertEqual(f.slots,[1,5,3,4])
    def test_empty_slots_and_lock(self):
        f=FocusSelector(4,1,lock=True)
        f.update([track(1)],0)
        self.assertEqual(f.slots,[1,None,None,None])
        f.update([track(2)],100)
        self.assertEqual(f.slots,[1,2,None,None])
    def test_head_roll(self):
        h=head_observation(track(1))
        self.assertAlmostEqual(h["roll"],45)
        self.assertAlmostEqual(h["x"],10)
    def test_unavailable_head(self):
        self.assertIsNone(head_observation(track(1,scores=[0,0,0])))
        self.assertIsNone(head_observation(track(1,scores=[1,1,0]))["roll"])
    def test_small_eye_spacing(self):
        self.assertIsNone(head_observation(track(1,points=[[1,1],[0,0],[2,2]]))["roll"])

if __name__=="__main__":
    unittest.main()
