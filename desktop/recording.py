"""Bounded native recorder: clean source + metadata, optional offline outputs."""
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from record_session import EdgeClient,record,atomic_json
from export_session import export_csv,export_face_samples,render_session,read_manifest,find_ffmpeg

FINALIZING={"stopping","saving","exporting","sampling","rendering"}
ACTIVE={"starting","recording","reconnecting"}|FINALIZING

@dataclass(frozen=True)
class Options:
    root: Path
    segment_seconds: int=300
    render: bool=False
    face_interval: int=0

class Recorder:
    def __init__(self,client,options):
        self.client=EdgeClient(client.url,client.token,getattr(client,"activity",None));self.options=options
        self.state_lock=threading.Lock();self.state={"state":"starting","frames":0,"face_samples":None,
            "raw_saved":False,"csv_saved":False,"render_saved":False}
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,name="native-session-recorder")
        self.thread.start()
    def snapshot(self):
        with self.state_lock:return dict(self.state)
    def update(self,values):
        with self.state_lock:
            values=dict(values);phase=values.get("state")
            if self.stop.is_set() and phase in {"recording","reconnecting"}:
                values.pop("state",None);phase=None
            if phase and phase!=self.state.get("state"):
                self.state["detail"]=""
                self.state.pop("remaining_events",None)
            if phase in FINALIZING:self.state.setdefault("finalize_started_s",time.monotonic())
            if phase in {"complete","error"}:self.state["finalize_finished_s"]=time.monotonic()
            for k,v in values.items():
                if v is not None:self.state[k]=v
    def stop_recording(self):
        # State and Stop event update atomically against worker progress.
        with self.state_lock:
            if self.state["state"] in {"starting","recording","reconnecting"}:
                self.state.update(state="stopping",detail="Waiting for final buffered data",finalize_started_s=time.monotonic())
            self.stop.set()
    def report(self,detail):
        self.update({"detail":detail})
    def run(self):
        o=self.options
        # No duplicate 720p files. Live preview continues independently.
        outputs=dict(archive_preview=False,require_preview=False,drain_on_stop=True,display_capture=False,
                     render=o.render,render_mode="full" if o.render else "off",
                     face_sample_seconds=o.face_interval,face_sample_consent=bool(o.face_interval))
        try:
            folder=record(self.client,o.root,o.segment_seconds,self.stop,self.update,outputs=outputs)
            self.update({"state":"exporting","folder":str(folder),"detail":"Preparing time-series logs"})
            manifest=read_manifest(folder)
            self.update({"raw_saved":bool(manifest.get("counts",{}).get("video",0))})
            if manifest.get("stop_reason")=="disk_reserve":
                self.update({"state":"complete","message":"Disk reserve reached; archives saved. Export data after freeing space."})
                return
            export_csv(folder,progress=self.report)
            self.update({"csv_saved":True})
            if o.face_interval:
                self.update({"state":"sampling","detail":"Reading exact matching source frames"})
                result=export_face_samples(folder,progress=self.report)
                manifest["face_samples"]=result
                atomic_json(folder/"session.json",manifest)
                self.update({"face_samples":result["samples"],"face_sample_note":result.get("empty_reason","")})
            if o.render:
                self.update({"state":"rendering","detail":"Preparing annotated video"})
                manifest["rendered_full"]=render_session(folder,"full",progress=self.report)
                atomic_json(folder/"session.json",manifest)
                self.update({"render_saved":bool(manifest["rendered_full"])})
            tail=manifest.get("stop_tail")
            warnings=[]
            if tail not in (None,"drained"):warnings.append("recording tail: "+str(tail))
            if manifest.get("history_missing",0):warnings.append(f"{manifest['history_missing']} missing history events")
            if not manifest.get("counts",{}).get("video",0):warnings.append("no archived source frames")
            if o.render and not manifest.get("rendered_full"):warnings.append("no annotated MP4 produced")
            warning="Session saved with warnings: "+"; ".join(warnings) if warnings else ""
            self.update({"state":"complete","message":warning or "Session saved"})
        except Exception as exc:self.update({"state":"error","message":str(exc)[:300]})
