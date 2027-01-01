import csv
import io
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from record_protocol import RecordHistory,event_header,read_packet
from record_session import MJPEGMatroska,record
from export_session import export_csv,MatchStream

class FakeClient:
    def __init__(self,stop,events):
        self.stop=stop;self.events=iter(events)
    def info(self):
        return dict(run_id="test",latest=5,sources={"video":10,"analysis":10},preview_frame=10,
                    resolution=[64,48],fps=15)
    def next(self,cursor,run_id):
        e=next(self.events,None)
        if e is None:self.stop.set()
        return e

def item(event,kind,seq,ts,clock,payload):
    return (dict(run_id="test",event_id=event,kind=kind,source_seq=seq,sensor_ns=ts,published_monotonic_ns=clock),
            payload if isinstance(payload,bytes) else json.dumps(payload).encode())

class RecordingTests(unittest.TestCase):
    def test_history_bounded_and_gap(self):
        h=RecordHistory(1800,10)
        for i in range(1,8):h.publish("video",i,i*100,b"x"*300)
        self.assertLessEqual(h.bytes,1800);self.assertEqual(h.snapshot()["oldest"],6)
        self.assertEqual(h.after(1)[0]["event_id"],6)
        a,b=h.after(6);self.assertEqual(read_packet(event_header(a)+b),(a,b))
        h.publish("video",8,800,b"x"*2000)
        self.assertEqual(h.snapshot()["oldest"],9);self.assertIsNone(h.after(7))
        h.publish("video",9,900,b"x")
        self.assertEqual(h.after(7)[0]["event_id"],9)

    def test_segment_gap_csv_and_original_jpeg(self):
        stop=threading.Event();jpeg=b"\xff\xd8test\xff\xd9";base=10_000_000_000
        a=dict(frame_id=11,sensor_ns=1_000_000_000,poses=[dict(box=[0,0,1,1],points=[[.1,.2,.9]]*17,score=.9)],
               faces=[dict(track_id=4,mesh_status="ok",points=[[.2,.3,.9]]*5,mesh=[[.1,.2,.3]]*468,
                           activity=dict(history=[[0,1,2,3]],motion_pct_eye_distance_s=1),box=[0,0,.5,.5])])
        scores=dict(frame_id=11,sensor_ns=1_000_000_000,scores=[.1,.1,.1,.1,.4,.1,.1],score_mode="logits")
        rows=[item(6,"video",11,1_000_000_000,base,jpeg),
              item(7,"analysis",11,1_000_000_000,base+1,a),
              item(8,"expression",1,1_000_000_000,base+2,dict(results={"4":scores,"2":dict(scores,frame_id=10)})),
              item(9,"expression",2,1_000_000_000,base+3,dict(results={"4":scores})),
              item(12,"video",14,1_200_000_000,base+5_000_000_000,jpeg)]
        with tempfile.TemporaryDirectory() as d:
            folder=record(FakeClient(stop,rows),Path(d),5,stop,lambda s:None,0)
            m=json.loads((folder/"session.json").read_text())
            self.assertEqual(m["state"],"complete");self.assertEqual(len(m["parts"]),2)
            self.assertEqual(m["history_missing"],2);self.assertEqual(m["source_id_gaps"]["video"],2)
            for p in m["parts"]:
                part=folder/p["name"]
                with (part/"frames.csv").open() as f:r=next(csv.DictReader(f))
                with (part/"clean_4k.mkv").open("rb") as f:
                    f.seek(int(r["jpeg_offset"]));self.assertEqual(f.read(int(r["jpeg_bytes"])),jpeg)
            data=export_csv(folder)
            with (data/"expression_scores.csv").open() as f:
                x=list(csv.DictReader(f));self.assertEqual(len(x),1);self.assertEqual(x[0]["track_id"],"4")
            with (data/"poses.csv").open() as f:self.assertEqual(len(list(csv.DictReader(f))),1)
            with (folder/"part_0001"/"events.jsonl").open() as f:raw=[json.loads(x) for x in f]
            self.assertNotIn("history",raw[0]["data"]["faces"][0]["activity"])

    def test_run_mismatch_keeps_partial(self):
        stop=threading.Event();x=item(6,"video",11,100,100,b"\xff\xd8x\xff\xd9")
        bad=item(7,"video",12,200,200,b"\xff\xd8x\xff\xd9");bad[0]["run_id"]="other"
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"run/event ID mismatch"):
                record(FakeClient(stop,[x,bad]),Path(d),5,stop,lambda s:None,0)
            folder=next(Path(d).iterdir())
            self.assertEqual(json.loads((folder/"session.json").read_text())["state"],"incomplete")
            self.assertTrue((folder/"part_0001.partial").exists())

    def test_exact_join(self):
        r=MatchStream(iter([dict(source_seq=2,sensor_ns=3,data={"yes":1}),
                            dict(source_seq=4,sensor_ns=7,data={"yes":2})]))
        self.assertIsNone(r.exact(1,1));self.assertIsNone(r.exact(2,4))
        self.assertEqual(r.exact(4,7),{"yes":2})

    @unittest.skipUnless(shutil.which("ffprobe"),"ffprobe optional")
    def test_container_pts(self):
        try:from PIL import Image
        except ImportError:self.skipTest("Pillow optional")
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"x.mkv";mux=MJPEGMatroska(path,64,48,15)
            output=io.BytesIO();Image.new("RGB",(64,48)).save(output,"JPEG")
            for ts in (100_000_000,167_000_000,300_000_000):mux.write(output.getvalue(),ts)
            mux.close()
            p=subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_name,width,height:packet=pts_time","-of","json",str(path)])
            info=json.loads(p)
            self.assertEqual(info["streams"][0]["codec_name"],"mjpeg")
            self.assertEqual([float(x["pts_time"]) for x in info["packets"]],[0,.067,.2])
