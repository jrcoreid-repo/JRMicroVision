"""Bounded native recorder: clean source + metadata, optional offline outputs."""
from dataclasses import dataclass
from pathlib import Path
import threading
from record_session import EdgeClient,record,atomic_json
from export_session import export_csv,export_face_samples,render_session,read_manifest,find_ffmpeg

ACTIVE={"starting","recording","reconnecting","stopping","exporting","sampling","rendering"}

@dataclass(frozen=True)
class Options:
    root: Path
    segment_seconds: int=300
    render: bool=False
    face_interval: int=0

class Recorder:
    def __init__(self,client,options):
        self.client=EdgeClient(client.url,client.token,getattr(client,"activity",None));self.options=options
        self.state_lock=threading.Lock();self.state={"state":"starting","frames":0,"face_samples":None}
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,name="native-session-recorder")
        self.thread.start()
    def snapshot(self):
        with self.state_lock:return dict(self.state)
    def update(self,values):
        with self.state_lock:
            for k,v in values.items():
                if v is not None and not(k=="state" and self.stop.is_set() and v in {"recording","reconnecting"}):
                    self.state[k]=v
    def stop_recording(self):
        self.stop.set()
        if self.snapshot()["state"] in {"starting","recording","reconnecting"}:self.update({"state":"stopping"})
    def run(self):
        o=self.options
        # No duplicate 720p files. Live preview continues independently.
        outputs=dict(archive_preview=False,require_preview=False,drain_on_stop=True,display_capture=False,
                     render=o.render,render_mode="full" if o.render else "off",
                     face_sample_seconds=o.face_interval,face_sample_consent=bool(o.face_interval))
        try:
            folder=record(self.client,o.root,o.segment_seconds,self.stop,self.update,outputs=outputs)
            self.update({"state":"exporting","folder":str(folder)})
            manifest=read_manifest(folder)
            if manifest.get("stop_reason")=="disk_reserve":
                self.update({"state":"complete","message":"Disk reserve reached; archives saved. Export data after freeing space."})
                return
            export_csv(folder)
            if o.face_interval:
                self.update({"state":"sampling"})
                result=export_face_samples(folder)
                manifest["face_samples"]=result
                atomic_json(folder/"session.json",manifest)
                self.update({"face_samples":result["samples"],"face_sample_note":result.get("empty_reason","")})
            if o.render:
                self.update({"state":"rendering"})
                manifest["rendered_full"]=render_session(folder,"full")
                atomic_json(folder/"session.json",manifest)
            tail=manifest.get("stop_tail")
            warning=("Session saved with a recording-tail warning: "+tail if tail not in (None,"drained") else "")
            self.update({"state":"complete","message":warning or "Session saved"})
        except Exception as exc:self.update({"state":"error","message":str(exc)[:300]})
