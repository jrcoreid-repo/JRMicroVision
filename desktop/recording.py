"""Native session recorder with a separate latest-only rendered-video writer."""
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from qt_compat import QtCore as C
from protocol import Latest
from record_session import EdgeClient, record, atomic_json
from export_session import export_csv, export_face_samples, render_session, read_manifest, find_ffmpeg
from display_record import DisplayArchive

ACTIVE={"starting","recording","reconnecting","stopping","exporting","sampling","rendering"}

@dataclass(frozen=True)
class Options:
    root: Path
    segment_seconds: int=300
    display: bool=True
    render: bool=False
    face_interval: int=0

class Recorder:
    def __init__(self,client,options):
        self.client=EdgeClient(client.url,client.token);self.options=options
        self.state_lock=threading.Lock();self.state={"state":"starting","frames":0,"preview_frames":0,"display_frames":0}
        self.stop=threading.Event();self.display_stop=threading.Event()
        self.latest=Latest();self.displays=Latest();self.last_offer=0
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
    def offer(self,rendered):
        # Called by GUI only after paint; no JPEG encoding or disk I/O here.
        state=self.snapshot()
        if self.stop.is_set() or not self.options.display or state.get("state")!="recording" or not state.get("session_id"):return
        pkt=rendered.decoded.packet
        # Newer frame IDs only; repeated paint/layout does not add duplicates.
        if pkt.frame_id<=max(self.last_offer,state.get("start_frame_floor",0)):return
        self.last_offer=pkt.frame_id
        self.latest.put((state["session_id"],state["folder"],pkt.frame_id,pkt.sensor_ns,rendered.image))
    def display_loop(self):
        archive=None;seq=0;seen=0
        try:
            while True:
                version,item=self.latest.get()
                if version!=seq and item is not None:
                    seq=version
                    session,folder,fid,ns,img=item
                    # QImage is immutable from GUI; each render owns a separate image.
                    if archive is None:
                        archive=DisplayArchive(Path(folder),self.options.segment_seconds,img.width(),img.height())
                    data=C.QByteArray();buf=C.QBuffer(data);buf.open(C.QIODevice.WriteOnly)
                    if not img.save(buf,"JPEG",85):raise RuntimeError("Native preview JPEG encode failed")
                    buf.close()
                    archive.write(fid,ns,bytes(data))
                    seen=archive.count
                    self.update({"display_frames":seen,"display_id_gaps":archive.gaps})
                elif self.display_stop.is_set():break
                self.display_stop.wait(.015)
        except Exception as exc:
            self.update({"display_error":str(exc)[:200]})
            self.stop.set()
        finally:
            if archive:
                try:archive.close()
                except Exception as exc:self.update({"display_error":str(exc)[:200]})
    def run(self):
        writer=None;folder=None
        o=self.options
        outputs=dict(require_preview=True,drain_on_stop=True,display_capture=o.display,render=o.render,render_mode="both",
                     face_sample_seconds=o.face_interval,face_sample_consent=bool(o.face_interval))
        try:
            if o.display:
                writer=threading.Thread(target=self.display_loop,name="native-rendered-writer")
                writer.start()
            folder=record(self.client,o.root,o.segment_seconds,self.stop,self.update,outputs=outputs)
            self.update({"state":"exporting","folder":str(folder)})
            self.display_stop.set()
            if writer:writer.join()
            manifest=read_manifest(folder);state=self.snapshot()
            manifest["display_archive"]={"frames":state.get("display_frames",0),"source_id_gaps":state.get("display_id_gaps",0),"kind":"native_qt_composite_jpeg","independent_part_clock":True,"error":state.get("display_error")}
            atomic_json(folder/"session.json",manifest)
            if manifest.get("stop_reason")=="disk_reserve":
                self.update({"state":"complete","message":"Disk reserve reached; archives saved. Export CSV after freeing space."})
                return
            export_csv(folder)
            if o.face_interval:
                self.update({"state":"sampling"})
                self.update({"face_samples":export_face_samples(folder)["samples"]})
            if o.render:
                self.update({"state":"rendering"})
                render_session(folder,"preview");render_session(folder,"full")
            tail=manifest.get("stop_tail")
            warning=state.get("display_error") or ("Session saved with a recording-tail warning: "+tail if tail not in (None,"drained") else "")
            self.update({"state":"error" if state.get("display_error") else "complete","message":warning or "Session saved"})
        except Exception as exc:self.update({"state":"error","message":str(exc)[:300]})
        finally:
            self.display_stop.set()
            if writer and writer.is_alive():writer.join()
