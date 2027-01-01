import json,tempfile,threading,unittest
from pathlib import Path
from record_session import record
from recording import Recorder,Options
from types import SimpleNamespace
from unittest.mock import patch
import time

class TailTests(unittest.TestCase):
    def test_bounded_drain(self):
        stop=threading.Event()
        class Client:
            calls=0
            def info(self):
                self.calls+=1
                return dict(run_id="test",latest=0 if self.calls==1 else 3,sources={},preview_frame=0,
                            resolution=[64,48],preview_resolution=[64,48],fps=15)
            def next(self,cursor,run_id):
                k=cursor+1
                if k==1:stop.set()
                return (dict(run_id="test",event_id=k,kind="video",source_seq=k,sensor_ns=k*100_000_000,
                             published_monotonic_ns=k*100_000_000),b"\xff\xd8test\xff\xd9")
        with tempfile.TemporaryDirectory() as d:
            updates=[]
            path=record(Client(),Path(d),5,stop,updates.append,0,{"drain_on_stop":True})
            m=json.loads((path/"session.json").read_text())
            self.assertEqual(m["counts"]["video"],3)
            self.assertEqual(m["stop_tail"],"drained")
            self.assertEqual(m["stop_event_cutoff"],3)
            self.assertIn(2,[u.get("remaining_events") for u in updates])
            self.assertIn(0,[u.get("remaining_events") for u in updates])
            self.assertEqual(updates[-1]["state"],"saving")

    def test_export_failure_keeps_saved_source_status(self):
        client=SimpleNamespace(url="http://127.0.0.1:8000",token="test")
        with tempfile.TemporaryDirectory() as d,patch("recording.record",return_value=Path(d)),patch("recording.read_manifest",return_value={"counts":{"video":1}}),patch("recording.export_csv",side_effect=OSError("Disk full")):
            r=Recorder(client,Options(Path(d)))
            r.thread.join(3)
            self.assertFalse(r.thread.is_alive())
            state=r.snapshot()
            self.assertEqual(state["state"],"error")
            self.assertTrue(state["raw_saved"]);self.assertFalse(state["csv_saved"])
            self.assertIn("Disk full",state["message"])
            self.assertGreaterEqual(state["finalize_finished_s"],state["finalize_started_s"])

    def test_stop_immediately_and_progress_has_real_phase(self):
        client=SimpleNamespace(url="http://127.0.0.1:8000",token="test")
        ready=threading.Event();continue_record=threading.Event()
        exporting=threading.Event();continue_export=threading.Event()
        with tempfile.TemporaryDirectory() as d:
            def fake_record(*args,**kwargs):
                update=args[4]
                update({"state":"recording","frames":12,"folder":d})
                ready.set();continue_record.wait(3)
                update({"state":"saving"})
                return Path(d)
            def fake_export(folder,progress=None):
                progress("Segment 1/2 · reading metadata");exporting.set();continue_export.wait(3)
            with patch("recording.record",side_effect=fake_record),patch("recording.read_manifest",return_value={"counts":{"video":12},"stop_tail":"drained"}),patch("recording.export_csv",side_effect=fake_export):
                r=Recorder(client,Options(Path(d)))
                try:
                    self.assertTrue(ready.wait(2));r.stop_recording()
                    self.assertEqual(r.snapshot()["state"],"stopping")
                    r.update({"state":"recording","frames":13})
                    self.assertEqual(r.snapshot()["state"],"stopping")
                    continue_record.set();self.assertTrue(exporting.wait(2))
                    state=r.snapshot()
                    self.assertEqual(state["state"],"exporting");self.assertTrue(state["raw_saved"])
                    self.assertEqual(state["detail"],"Segment 1/2 · reading metadata")
                finally:
                    continue_record.set();continue_export.set();r.thread.join(4)
                state=r.snapshot()
                self.assertEqual(state["state"],"complete")
                self.assertTrue(state["csv_saved"]);self.assertEqual(state["message"],"Session saved")

