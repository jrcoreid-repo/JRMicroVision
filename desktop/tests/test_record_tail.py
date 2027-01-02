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
            commits=[]
            def on_commit(folder,manifest):
                disk=json.loads((folder/"session.json").read_text())
                self.assertEqual(disk["parts"],manifest["parts"])
                for part in disk["parts"]:self.assertTrue((folder/part["name"]).is_dir())
                commits.append(len(disk["parts"]))
            path=record(Client(),Path(d),5,stop,updates.append,0,{"drain_on_stop":True},on_commit=on_commit)
            self.assertEqual(commits,[0,1])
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


    def test_background_exports_before_stop_with_cross_part_match(self):
        import csv,io
        from PIL import Image
        from record_session import Segment,atomic_json
        client=SimpleNamespace(url="http://127.0.0.1:8000",token="test")
        first_ready=threading.Event();release=threading.Event()
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);info={"resolution":[320,180],"fps":15}
            b=io.BytesIO();Image.new("RGB",(320,180),"red").save(b,"JPEG");jpeg=b.getvalue()
            def fake_record(client,root,seconds,stop,progress,outputs=None,on_commit=None):
                m=dict(source=info,outputs=outputs,parts=[],counts={"video":2},stop_tail="drained")
                def commit(segment=None):
                    if segment:m["parts"].append(segment.close())
                    atomic_json(folder/"session.json",m);on_commit(folder,m)
                def add(seg,event,kind,seq,ts):
                    hdr=dict(event_id=event,kind=kind,source_seq=seq,sensor_ns=ts)
                    payload=jpeg if kind=="video" else json.dumps(dict(frame_id=seq,sensor_ns=ts,poses=[],faces=[dict(track_id=4,score=.9,box=[.1,.1,.8,.9])])).encode()
                    seg.event(hdr,payload,0)
                commit();progress({"state":"recording","folder":d})
                a=Segment(folder,1,info)
                add(a,1,"video",1,1_000_000_000)
                add(a,2,"analysis",1,1_000_000_000)
                add(a,3,"video",2,7_000_000_000)
                commit(a)
                first_ready.set();release.wait(5)
                # Analysis for frame 2 arrives in the next segment.
                c=Segment(folder,2,info)
                add(c,4,"analysis",2,7_000_000_000);commit(c)
                progress({"state":"saving"});return folder
            with patch("recording.record",side_effect=fake_record):
                r=Recorder(client,Options(folder,5,face_interval=5))
                try:
                    self.assertTrue(first_ready.wait(3))
                    until=time.monotonic()+3
                    while time.monotonic()<until and not list((folder/"face_samples.partial").rglob("*.jpg")):
                        time.sleep(.02)
                    self.assertEqual(len(list((folder/"face_samples.partial").rglob("*.jpg"))),1)
                    self.assertTrue((folder/"data.partial").is_dir())
                    self.assertFalse((folder/"data").exists())
                    self.assertEqual(r.snapshot()["state"],"recording")
                    r.stop_recording()
                finally:
                    release.set();r.thread.join(5)
                self.assertFalse(r.thread.is_alive())
                self.assertEqual(r.snapshot()["state"],"complete",r.snapshot())
                self.assertEqual(r.snapshot()["face_samples"],2)
                with (folder/"face_samples/index.csv").open() as f:
                    self.assertEqual([int(x["frame_id"]) for x in csv.DictReader(f)],[1,2])
                with (folder/"data/observations.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))),2)
                self.assertFalse((folder/"face_samples.partial").exists())
