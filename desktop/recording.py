"""Bounded native recorder: acquisition and dataset export only."""
from dataclasses import dataclass
from pathlib import Path
import threading
import os
import time
from record_session import EdgeClient,record,atomic_json
from export_session import export_csv,export_face_samples,read_manifest,find_ffmpeg

FINALIZING={"stopping","saving","exporting","sampling","rendering"}
ACTIVE={"starting","recording","reconnecting"}|FINALIZING

@dataclass(frozen=True)
class Options:
    root: Path
    segment_seconds: int=60
    render: bool=False  # Legacy option, ignored: rendering is always offline.
    face_interval: int=0

class ClosedParts:
    """Independent streaming cursors over atomically committed archive parts."""
    def __init__(self,folder,manifest):
        self.folder=Path(folder)
        self.manifest={"source":dict(manifest["source"]),"outputs":dict(manifest["outputs"])}
        self.condition=threading.Condition();self.paths=[];self.done=False;self.cancel=False
    def publish(self,manifest):
        with self.condition:
            self.paths=[self.folder/p["name"] for p in manifest["parts"]]
            self.condition.notify_all()
    def finish(self,cancel=False):
        with self.condition:
            self.cancel=cancel;self.done=True;self.condition.notify_all()
    def check(self):
        with self.condition:
            if self.cancel:raise RuntimeError("Background export stopped; source files preserved")
    def __call__(self):
        index=0
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.cancel or self.done or index<len(self.paths))
                if self.cancel:raise RuntimeError("Background export stopped; source files preserved")
                if index>=len(self.paths):return
                path=self.paths[index]
            yield path
            index+=1

class Recorder:
    def __init__(self,client,options):
        self.client=EdgeClient(client.url,client.token,getattr(client,"activity",None));self.options=options
        self.state_lock=threading.Lock();self.state={"state":"starting","frames":0,"face_samples":None,
            "raw_saved":False,"csv_saved":False,"render_saved":False}
        self.stop=threading.Event();self.parts=None;self.jobs={};self.results={};self.errors={}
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
    def background_progress(self,name,detail):
        self.parts.check()
        self.update({name+"_detail":detail})
    def background_export(self,name,exporter):
        try:
            if os.name=="nt":
                # Best effort: prioritize the live receiver/writer and UI.
                try:
                    import ctypes
                    kernel=ctypes.windll.kernel32
                    kernel.GetCurrentThread.restype=ctypes.c_void_p
                    kernel.SetThreadPriority.argtypes=[ctypes.c_void_p,ctypes.c_int]
                    kernel.SetThreadPriority(kernel.GetCurrentThread(),-1)
                except (AttributeError,OSError):pass
            result=exporter(self.parts.folder,progress=lambda detail:self.background_progress(name,detail),part_source=self.parts,manifest=self.parts.manifest)
            self.results[name]=result
            self.update({name+"_done":True})
        except Exception as exc:
            self.errors[name]=exc
            self.update({name+"_failed":True,name+"_detail":str(exc)[:200]})
    def committed(self,folder,manifest):
        if self.parts is None:
            self.parts=ClosedParts(folder,manifest)
            tasks=[("csv",export_csv)]
            if self.options.face_interval:tasks.append(("crop",export_face_samples))
            for name,exporter in tasks:
                self.update({name+"_detail":"Waiting for first closed segment"})
                thread=threading.Thread(target=self.background_export,args=(name,exporter),name="session-"+name)
                self.jobs[name]=thread;thread.start()
        self.parts.publish(manifest)
    def finish_workers(self,cancel=False):
        if self.parts:
            self.parts.finish(cancel)
            for thread in self.jobs.values():thread.join()
    def run(self):
        o=self.options
        # No duplicate 720p files. Live preview continues independently.
        outputs=dict(archive_preview=False,require_preview=False,drain_on_stop=True,display_capture=False,
                     render=False,render_mode="off",render_deferred=True,
                     face_sample_seconds=o.face_interval,face_sample_consent=bool(o.face_interval))
        try:
            folder=record(self.client,o.root,o.segment_seconds,self.stop,self.update,outputs=outputs,on_commit=self.committed)
            self.update({"state":"exporting","folder":str(folder),"detail":"Preparing time-series logs"})
            manifest=read_manifest(folder)
            self.update({"raw_saved":bool(manifest.get("counts",{}).get("video",0))})
            if manifest.get("stop_reason")=="disk_reserve":
                self.finish_workers(cancel=True)
                self.update({"state":"complete","message":"Disk reserve reached; archives saved. Export data after freeing space."})
                return
            if self.parts:
                self.parts.finish()
                self.jobs["csv"].join()
                if "csv" in self.errors:raise self.errors["csv"]
            else:export_csv(folder,progress=self.report)
            self.update({"csv_saved":True})
            if o.face_interval:
                self.update({"state":"sampling","detail":"Reading exact matching source frames"})
                if self.parts:
                    self.jobs["crop"].join()
                    if "crop" in self.errors:raise self.errors["crop"]
                    result=self.results["crop"]
                else:result=export_face_samples(folder,progress=self.report)
                manifest["face_samples"]=result
                atomic_json(folder/"session.json",manifest)
                self.update({"face_samples":result["samples"],"face_sample_note":result.get("empty_reason","")})
            tail=manifest.get("stop_tail")
            warnings=[]
            if tail not in (None,"drained"):warnings.append("recording tail: "+str(tail))
            if manifest.get("history_missing",0):warnings.append(f"{manifest['history_missing']} missing history events")
            if not manifest.get("counts",{}).get("video",0):warnings.append("no archived source frames")
            warning="Session saved with warnings: "+"; ".join(warnings) if warnings else ""
            self.update({"state":"complete","message":warning or "Session saved"})
        except Exception as exc:
            self.finish_workers(cancel=True)
            if self.parts:
                try:
                    m=read_manifest(self.parts.folder)
                    self.update({"raw_saved":any(p.get("counts",{}).get("video",0) for p in m["parts"]),
                                 "csv_saved":bool((self.parts.folder/"data").is_dir())})
                except (OSError,ValueError,KeyError):pass
            self.update({"state":"error","message":str(exc)[:300]})
