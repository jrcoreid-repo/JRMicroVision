"""Independent offline worker. Never opens the camera or network."""
from pathlib import Path
import re
import threading
import time
from export_session import read_manifest,export_csv,export_face_samples,render_session,audio_info,find_ffmpeg
from record_session import atomic_json
from analysis_report import generate_report

def inspect_project(folder):
    root=Path(folder).resolve()
    m=read_manifest(root)
    if m.get("state")!="complete":raise ValueError("Choose a completed recording (session.json state must be complete).")
    if not isinstance(m.get("parts"),list) or not m["parts"]:raise ValueError("Session has no completed segments.")
    video=audio=0
    for p in m["parts"]:
        name=p.get("name")
        if not isinstance(name,str) or not re.fullmatch(r"part_\d{4,}",name):raise ValueError("Invalid segment name.")
        part=root/name
        if not (part/"events.jsonl").is_file() or not (part/"frames.csv").is_file():raise ValueError(f"{name}: missing source index or metadata.")
        if (part/"clean_4k.mkv").is_file():video+=1
        if audio_info(part):audio+=1
    return root,m,video,audio

class AnalysisJob:
    def __init__(self,folder,render=True):
        self.folder=Path(folder);self.render=render;self.lock=threading.Lock();self.stop=threading.Event()
        self.state=dict(state="working",phase="Opening project",detail="",started=time.monotonic())
        self.thread=threading.Thread(target=self.run,name="offline-analysis",daemon=False);self.thread.start()
    def update(self,**kw):
        with self.lock:self.state.update(kw)
    def snapshot(self):
        with self.lock:return dict(self.state)
    def report(self,detail):self.update(detail=detail)
    def run(self):
        try:
            root,m,video,audio=inspect_project(self.folder)
            self.update(phase="Preparing CSV data")
            export_csv(root,progress=self.report)
            choices=m.get("outputs",{})
            if choices.get("face_sample_consent") is True and choices.get("face_sample_seconds"):
                self.update(phase="Checking consented face crops",detail="")
                result=export_face_samples(root,progress=self.report)
                m["face_samples"]=result;atomic_json(root/"session.json",m)
            results=root/"analysis_results";results.mkdir(exist_ok=True)
            (results/"rendered").mkdir(exist_ok=True)
            self.update(folder=str(results),phase="Generating report",detail="")
            report=generate_report(root,results,self.report)
            self.update(report=str(report))
            if self.render and not self.stop.is_set():
                if not video:raise ValueError("No source videos found for rendering; report is available.")
                self.update(phase="Rendering annotated MP4",detail="")
                outputs=render_session(root,"full",self.report,output_dir=results/"rendered",cancel=self.stop.is_set)
                self.update(rendered=len(outputs))
                if len(outputs)<video:
                    self.update(state="stopped" if self.stop.is_set() else "error",phase="Stopped after completed segment",detail=f"{len(outputs)}/{video} videos available. Run again to resume.");return
            elif self.render and self.stop.is_set():
                self.update(state="stopped",phase="Stopped before rendering",detail="Report saved. Run again to render videos.");return
            self.update(state="complete",phase="Analysis saved",detail="Report and requested outputs are ready.")
        except Exception as exc:self.update(state="error",phase="Analysis failed",detail=str(exc))
