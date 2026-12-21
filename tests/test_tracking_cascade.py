"""Synthetic geometry tests. No real faces/identity data or model inference."""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.person_first import BoxDetection,ConfidenceCascadeTracker,PersonBoxTracker
from microvision.focus import ForegroundFocusSelector
from microvision.continuity import VisualContinuity

def box(x,y=20,w=50,h=100,c=.9):
    return BoxDetection(np.array([x,y,x+w,y+h],float),c)

class CascadeTests(unittest.TestCase):
    def test_low_score_never_seeds_and_recovers_recent_confirmed_track(self):
        t=ConfidenceCascadeTracker()
        self.assertEqual(t.update([box(10,c=.2)],0,30),[])
        self.assertEqual(t.next_id,1)
        t.update([box(10)],1,30)
        t.update([box(12)],2,30)
        d=box(14,c=.2)
        r=t.update([d,box(200,c=.2)],3,30)
        self.assertEqual([a.id for a in r],[1])
        self.assertEqual(t.status[id(d)],"weak_match")
        self.assertEqual(t.totals["weak_matches"],1)

    def test_order_permutation_and_short_dropout(self):
        for fps in (30,120):
            t=ConfidenceCascadeTracker(max_missing=round(.8*fps))
            t.update([box(10),box(200)],0,fps)
            r=t.update([box(202),box(12)],1,fps)
            self.assertEqual([(a.id,a.detection.box[0]) for a in r],[(1,12),(2,202)])
            self.assertEqual([a.id for a in t.update([box(204)],2,fps)],[2])
            self.assertEqual([a.id for a in t.update([box(16),box(206)],3,fps)],[1,2])
            self.assertEqual(t.totals["recovered_after_gap"],1)

    def test_conflict_abstention_no_new_id_and_short_recovery(self):
        t=ConfidenceCascadeTracker()
        t.update([box(10),box(30)],0,30)
        d=box(20)
        self.assertEqual(t.update([d],1,30),[])
        self.assertEqual(t.uncertain_ids,{1,2})
        self.assertEqual(t.status[id(d)],"ambiguous")
        self.assertEqual(t.next_id,3)
        self.assertEqual([a.id for a in t.update([box(12),box(32)],2,30)],[1,2])

    def test_merged_box_and_prolonged_conflict_end_old_ids(self):
        t=ConfidenceCascadeTracker()
        t.update([box(10),box(50)],0,30)
        for frame in range(1,11):
            d=box(8,w=96)
            self.assertEqual(t.update([d],frame,30),[])
            self.assertEqual(t.status[id(d)],"ambiguous")
        r=t.update([box(10),box(50)],11,30)
        self.assertEqual([a.id for a in r],[3,4])
        self.assertEqual(t.totals["retired_ambiguous"],2)

    def test_weak_box_cannot_steal_high_match(self):
        t=ConfidenceCascadeTracker()
        t.update([box(10),box(100)],0,30)
        t.update([box(12),box(102)],1,30)
        r=t.update([box(14),box(15,c=.2)],2,30)
        self.assertEqual([a.id for a in r],[1])
        self.assertEqual(t.totals["weak_matches"],0)

    def test_expired_track_never_reuses_id(self):
        t=ConfidenceCascadeTracker(max_missing=3)
        t.update([box(10)],0,30)
        self.assertEqual(t.update([],4,30),[])
        self.assertEqual([a.id for a in t.update([box(10)],5,30)],[2])

    def test_four_locked_slots_and_weak_scores_do_not_seed_focus(self):
        t=ConfidenceCascadeTracker()
        f=ForegroundFocusSelector(4,lock=True,warmup_frames=4,min_hits=3,min_confidence=.4)
        for fi in range(4):
            people=[box(j*200,w=100-j*5,c=.9) for j in range(5)]
            if fi>=2:people[-1]=box(800,w=80,c=.2)
            f.update(t.update(people,fi,30),fi)
        self.assertEqual(f.slots,[1,2,3,4])
        f.update(t.update([box(800,w=80,c=.9)],4,30),4)
        self.assertEqual(f.slots,[1,2,3,4])

    def test_cache_invalidation(self):
        v=VisualContinuity()
        v.body={1:object(),2:object()};v.face={1:object()};v.face_tiles={1:object()}
        v.invalidate({1})
        self.assertEqual(set(v.body),{2})
        self.assertFalse(v.face or v.face_tiles)

    def test_weak_confidence_dip_improves_coverage_vs_legacy(self):
        old=PersonBoxTracker();new=ConfidenceCascadeTracker()
        a=b=0
        for frame in range(20):
            score=.2 if 4<=frame<12 else .9
            d=box(10+frame*2,c=score)
            a+=sum(t.id==1 for t in old.update([d] if score>=.4 else [],frame,30))
            b+=sum(t.id==1 for t in new.update([d],frame,30))
        self.assertEqual((a,b),(12,20))

if __name__=="__main__":unittest.main()
