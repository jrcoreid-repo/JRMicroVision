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

    def test_ethernet_telemetry_csv(self):
        stop=threading.Event();base=10_000_000_000
        rows=[item(6,"video",11,1_000_000_000,base,b"\xff\xd8x\xff\xd9"),
              item(7,"telemetry",1,None,base+1,{"system":{"ethernet":{"rx_bps":250000,"tx_bps":18000000,"total_bps":18250000}}}),
              item(8,"telemetry",2,None,base+2,{"system":{"ethernet":{"available":False}}})]
        with tempfile.TemporaryDirectory() as d:
            folder=record(FakeClient(stop,rows),Path(d),5,stop,lambda s:None,0)
            updates=[]
            with (export_csv(folder,progress=updates.append)/"telemetry.csv").open() as f:
                csv_rows=list(csv.DictReader(f))
            self.assertTrue(any("reading metadata" in x for x in updates))
            self.assertEqual(updates[-1],"Finalizing CSV files")
            self.assertEqual(len(csv_rows),2)
            self.assertEqual([csv_rows[0][k] for k in ("ethernet_rx_bps","ethernet_tx_bps","ethernet_total_bps")],
                             ["250000","18000000","18250000"])
            self.assertEqual(csv_rows[1]["ethernet_total_bps"],"")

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

class PreviewAndPhotoTests(unittest.TestCase):
    def test_preview_packet_kind(self):
        h=RecordHistory(4096,10);h.publish("preview",1,100,b"jpeg")
        a,b=h.after(0);self.assertEqual(read_packet(event_header(a)+b),(a,b))

    def test_preview_archive_and_interval_photos(self):
        try:from PIL import Image
        except ImportError:self.skipTest("Pillow optional")
        from export_session import export_face_samples,render_session
        def jpg(size,color):
            b=io.BytesIO();Image.new("RGB",size,color).save(b,"JPEG");return b.getvalue()
        full=jpg((320,180),"red");preview=jpg((160,90),"green")
        stop=threading.Event();clock=20_000_000_000
        class Client(FakeClient):
            def info(self):
                return dict(super().info(),resolution=[320,180],preview_resolution=[160,90])
        ev=[]
        for seq,ts,publication,mismatch in [(11,1_000_000_000,clock,False),
                                             (12,2_000_000_000,clock+1_000_000_000,False),
                                             (13,11_000_000_000,clock+10_000_000_000,True),
                                             (14,12_000_000_000,clock+11_000_000_000,False)]:
            evt=6+len(ev)
            a_ts=ts+1 if mismatch else ts
            data=dict(frame_id=seq,sensor_ns=a_ts,poses=[],faces=[
                dict(track_id=4,score=.9,box=[.1,.1,.6,.8],mesh_status="small"),
                dict(track_id=8,score=.9,box=[.1,.1,.15,.15],mesh_status="small")])
            ev.extend([item(evt,"video",seq,ts,publication,full),
                       item(evt+1,"preview",seq,ts,publication+1,preview),
                       item(evt+2,"analysis",seq,a_ts,publication+2,data)])
        with tempfile.TemporaryDirectory() as d:
            path=record(Client(stop,ev),Path(d),5,stop,lambda s:None,0,
                        dict(require_preview=True,face_sample_seconds=10,face_sample_consent=True))
            m=json.loads((path/"session.json").read_text());self.assertEqual(m["counts"]["preview"],4)
            self.assertEqual(m["preview_payload_bytes"],4*len(preview))
            for p in m["parts"]:
                part=path/p["name"]
                with (part/"preview_frames.csv").open() as f:
                    for r in csv.DictReader(f):
                        with (part/"preview_720p.mkv").open("rb") as v:
                            v.seek(int(r["jpeg_offset"]));self.assertEqual(v.read(int(r["jpeg_bytes"])),preview)
            data=export_csv(path)
            with (data/"preview_frames.csv").open() as f:self.assertEqual(len(list(csv.DictReader(f))),4)
            # Consent is mandatory even when files and landmarks are available.
            denied=dict(m,outputs={"face_sample_seconds":10,"face_sample_consent":False})
            (path/"session.json").write_text(json.dumps(denied))
            with self.assertRaisesRegex(ValueError,"not explicitly consented"):export_face_samples(path)
            self.assertFalse((path/"face_samples").exists())
            (path/"session.json").write_text(json.dumps(m))
            updates=[];result=export_face_samples(path,progress=updates.append);self.assertEqual(result["samples"],2)
            self.assertIn("2 crops saved",updates[-1])
            with (path/"face_samples"/"index.csv").open() as f:photos=list(csv.DictReader(f))
            self.assertEqual([int(r["frame_id"]) for r in photos],[11,14])
            self.assertEqual([r["track_id"] for r in photos],["4","4"])
            for row in photos:
                with Image.open(path/"face_samples"/row["file"]) as crop:
                    self.assertEqual(crop.size,(160,126))
            self.assertEqual(export_face_samples(path),result)
            # Optional real decoder/encoder available in the development harness.
            if shutil.which("ffmpeg") and shutil.which("ffprobe"):
                updates=[];rendered=render_session(path,"preview",progress=updates.append);self.assertEqual(len(rendered),2)
                self.assertTrue(any("encoding H.264 MP4" in x for x in updates))
                for name in rendered:
                    result=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_name,width,height","-of","json",str(path/name)]))
                    self.assertEqual(result["streams"][0]["codec_name"],"h264")
                    self.assertEqual(result["streams"][0]["width"],160)

    def test_source_only_legacy_preview_discard_and_crop(self):
        try:from PIL import Image
        except ImportError:self.skipTest("Pillow optional")
        from export_session import export_face_samples
        b=io.BytesIO();Image.new("RGB",(320,180),"blue").save(b,"JPEG");jpeg=b.getvalue()
        stop=threading.Event()
        class Client(FakeClient):
            def info(self):
                return dict(super().info(),resolution=[320,180],preview_resolution=[160,90])
        rows=[item(6,"video",11,100,100,jpeg),item(7,"preview",11,100,101,jpeg),
              item(8,"analysis",11,100,102,dict(frame_id=11,sensor_ns=100,poses=[],faces=[dict(track_id=7,score=.9,box=[.1,.1,.8,.9])]))]
        with tempfile.TemporaryDirectory() as d:
            path=record(Client(stop,rows),Path(d),5,stop,lambda _:None,0,dict(archive_preview=False,face_sample_seconds=5,face_sample_consent=True))
            m=json.loads((path/"session.json").read_text())
            self.assertEqual(m["preview_discarded"],1)
            self.assertEqual(m["history_missing"],0)
            self.assertEqual(m["last_event_cursor"],8)
            self.assertFalse(list(path.rglob("*720p*")))
            self.assertFalse((export_csv(path)/"preview_frames.csv").exists())
            result=export_face_samples(path)
            self.assertEqual(result["samples"],1)
            self.assertEqual(result["matched_frames"],1)
            self.assertTrue(list((path/"face_samples").rglob("*.jpg")))
            from export_session import render_session
            if shutil.which("ffmpeg") and shutil.which("ffprobe"):
                rendered=render_session(path,"full");self.assertEqual(len(rendered),1)
                self.assertTrue(rendered[0].endswith("rendered_1080p.mp4"))
                self.assertFalse(list(path.rglob("*720p*")))
