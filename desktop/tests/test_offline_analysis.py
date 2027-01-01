import io,json,tempfile,threading,unittest,wave,subprocess,shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from record_session import record
from recording import Recorder,Options
from analysis_job import AnalysisJob,inspect_project
from export_session import render_audio_args

class OfflineTests(unittest.TestCase):
    def make_project(self,root):
        from PIL import Image
        b=io.BytesIO();Image.new("RGB",(160,96),"#567086").save(b,"JPEG");jpg=b.getvalue()
        stop=threading.Event();events=[]
        for n,ts in enumerate((1_000_000_000,1_100_000_000,1_200_000_000,7_000_000_000,7_100_000_000),1):
            def add(kind,seq,payload):
                idx=len(events)+1
                events.append((dict(run_id="a",event_id=idx,kind=kind,source_seq=seq,sensor_ns=ts,published_monotonic_ns=ts+idx),
                               payload if isinstance(payload,bytes) else json.dumps(payload).encode()))
            add("video",n,jpg)
            add("analysis",n,dict(frame_id=n,sensor_ns=ts,poses=[],faces=[dict(track_id=3,box=[0,0,.9,.9],mesh_status="small",activity={"eye_opening_pct":15},head_pose=dict(frame_id=n,sensor_ns=ts,status="ok",mode="approximate",pitch_deg=2,yaw_deg=-5,roll_deg=1,axes=[[.5,.5],[.6,.5],[.5,.6],[.45,.45]]))]))
            add("expression",n,dict(results={"3":dict(frame_id=n,sensor_ns=ts,scores=[.1,.1,.1,.4,.1,.1,.1],score_mode="logits")}))
        class Client:
            def info(self):return dict(run_id="a",latest=0,sources={},resolution=[160,96],fps=10,archive_fps=10)
            def next(self,cursor,run_id):
                if cursor>=len(events):stop.set();return None
                return events[cursor]
        return record(Client(),root,5,stop,lambda s:None,0,{"archive_preview":False})
    def test_stop_does_not_render_even_with_legacy_option(self):
        client=SimpleNamespace(url="http://127.0.0.1:8000",token="test")
        with tempfile.TemporaryDirectory() as d,patch("recording.record",return_value=Path(d)) as r,patch("recording.read_manifest",return_value={"counts":{"video":1}}),patch("recording.export_csv"):
            rec=Recorder(client,Options(Path(d),render=True));rec.thread.join(5)
            self.assertEqual(rec.snapshot()["state"],"complete")
            self.assertFalse(r.call_args.kwargs["outputs"]["render"])
            self.assertTrue(r.call_args.kwargs["outputs"]["render_deferred"])
    def test_report_and_audio_render(self):
        try:import PIL
        except ImportError:self.skipTest("Pillow not installed")
        with tempfile.TemporaryDirectory() as d:
            session=self.make_project(Path(d));part=session/"part_0001"
            # A synthetic silent PCM sidecar; it begins 50ms after the first source frame.
            with wave.open(str(part/"audio.wav"),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(48000);f.writeframes(bytes(48000*2))
            (part/"audio.json").write_text(json.dumps({"clock":"camera_sensor_ns","start_sensor_ns":1_050_000_000}))
            self.assertEqual(inspect_project(session)[2:],(2,1))
            self.assertIn("adelay=50:all=1", " ".join(render_audio_args(part,"frames.csv",10)))
            old=session/"analysis_results"/"report";old.mkdir(parents=True)
            (old/"summary.json").write_text(json.dumps({"session_id":"legacy"}))
            (old/"index.html").write_text("Legacy report")
            job=AnalysisJob(session,False);job.thread.join(20)
            self.assertEqual(job.snapshot()["state"],"complete",job.snapshot())
            report=session/"analysis_results"/"report"
            self.assertTrue((report/"index.html").is_file())
            self.assertEqual((report.parent/"report_previous_001"/"index.html").read_text(),"Legacy report")
            self.assertEqual(json.loads((report/"summary.json").read_text())["report_schema"],2)
            self.assertTrue((report/"classroom_minutes.csv").is_file())
            self.assertTrue((report/"audio_levels.csv").is_file())
            self.assertTrue((report/"charts"/"track_0001_expression.svg").is_file())
            self.assertTrue((report/"charts"/"track_0001_head_pose.svg").is_file())
            self.assertTrue((session/"data"/"head_pose.csv").is_file())
            self.assertEqual(json.loads((report/"summary.json").read_text())["temporary_track_ids"],1)
            if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):return
            job=AnalysisJob(session,True);job.thread.join(60)
            self.assertEqual(job.snapshot()["state"],"complete",job.snapshot())
            for i in (1,2):
                file=session/"analysis_results"/"rendered"/f"part_{i:04d}"/"rendered_1080p.mp4"
                self.assertTrue(file.is_file())
                result=subprocess.check_output(["ffprobe","-v","error","-show_entries","stream=codec_type","-of","json",str(file)])
                self.assertEqual([x["codec_type"] for x in json.loads(result)["streams"]],["video","audio"] if i==1 else ["video"])
            before=(session/"data"/"frames.csv").stat().st_mtime_ns
            job=AnalysisJob(session,True);job.thread.join(10)
            self.assertEqual(job.snapshot()["state"],"complete")
            self.assertEqual((session/"data"/"frames.csv").stat().st_mtime_ns,before)
