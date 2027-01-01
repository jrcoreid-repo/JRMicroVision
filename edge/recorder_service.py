#!/usr/bin/env python3
"""Local-only laptop dashboard and recorder; run with Python 3.10+."""
import argparse
import getpass
import importlib.util
import json
import os
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from record_session import EdgeClient, record
from export_session import export_csv, render_session, read_manifest, export_face_samples, find_ffmpeg
from display_record import DisplayArchive

HERE=Path(__file__).resolve().parent

class Manager:
    def __init__(self,client,root,min_free):
        self.client=client;self.root=root;self.min_free=min_free
        self.lock=threading.Lock();self.thread=None;self.stop=None
        self.photos_available=bool(importlib.util.find_spec("PIL"))
        self.render_available=bool(self.photos_available and find_ffmpeg())
        self.display=None;self.seconds=300
        self.state=dict(state="idle",paired=bool(client.token),render_available=self.render_available,photos_available=self.photos_available,root=str(root))

    def snapshot(self):
        with self.lock:return dict(self.state)

    def update(self,values):
        with self.lock:
            for k,v in values.items():
                if v is not None and not (k=="state" and self.stop and self.stop.is_set() and v in ("recording","reconnecting")):
                    self.state[k]=v
            if values.get("state")=="recording":self.state.pop("message",None)

    def pair(self,pin):
        with self.lock:
            if self.thread and self.thread.is_alive():raise ValueError("Session active")
            try:self.client.pair(pin)
            except HTTPError as exc:
                raise ValueError("Too many attempts; wait one minute" if exc.code==429 else "PIN rejected") from exc
            except OSError as exc:raise ValueError("jrcore-edgeAI unavailable; check Ethernet") from exc
            self.state["paired"]=True

    def disconnect(self):
        with self.lock:
            if self.thread and self.thread.is_alive():raise ValueError("Stop the session first")
            self.client.token="";self.state["paired"]=False

    def capture_display(self,session,frame_id,sensor_ns,jpeg):
        with self.lock:
            if self.state.get("state")!="recording" or session!=self.state.get("session_id") or not self.state.get("outputs",{}).get("display_capture"):
                return
            if self.display is None:self.display=DisplayArchive(Path(self.state["folder"]),self.seconds)
            if self.display.write(frame_id,sensor_ns,jpeg):
                self.state.update(display_frames=self.display.count,display_id_gaps=self.display.gaps)

    def close_display(self):
        with self.lock:
            if self.display:
                try:self.display.close()
                finally:self.display=None

    def start(self,seconds,render,consent,render_mode="both",face_seconds=0,face_consent=False,display_capture=True):
        if not self.client.token:raise ValueError("Pair the device first")
        if type(display_capture) is not bool:raise ValueError("Invalid display option")
        if consent is not True:raise ValueError("Confirm participant consent before starting")
        if type(seconds) is not int or not 5<=seconds<=1800:raise ValueError("Segment length must be 5–1800 seconds")
        if type(render) is not bool or (render and not self.render_available):
            raise ValueError("MP4 rendering needs Pillow and FFmpeg on PATH")
        if render_mode not in ("preview","full","both"):raise ValueError("Invalid render mode")
        if type(face_seconds) is not int or not (face_seconds==0 or 5<=face_seconds<=300):
            raise ValueError("Face photo interval must be off or 5–300 seconds")
        if face_seconds and (face_consent is not True or not self.photos_available):
            raise ValueError("Face photos require explicit participant consent and Pillow")
        outputs=dict(require_preview=True,display_capture=display_capture,render=render,render_mode=render_mode,
                     face_sample_seconds=face_seconds,face_sample_consent=bool(face_seconds and face_consent is True))
        with self.lock:
            if self.thread and self.thread.is_alive():raise ValueError("Previous session still active")
            self.stop=threading.Event();self.seconds=seconds
            self.state=dict(state="starting",paired=True,display_frames=0,display_id_gaps=0,frames=0,parts=0,bytes=0,elapsed_s=0,history_missing=0,
                            video_id_gaps=0,preview_id_gaps=0,preview_frames=0,render_available=self.render_available,
                            photos_available=self.photos_available,root=str(self.root),outputs=outputs)
            self.thread=threading.Thread(target=self.run,args=(seconds,outputs),name="session-recorder")
            self.thread.start()

    def run(self,seconds,outputs):
        folder=None
        try:
            folder=record(self.client,self.root,seconds,self.stop,self.update,self.min_free,outputs)
            self.update(dict(state="exporting",folder=str(folder)))
            self.close_display()
            from record_session import atomic_json
            manifest=read_manifest(folder)
            snap=self.snapshot()
            manifest["display_archive"]={"frames":snap.get("display_frames",0),"source_id_gaps":snap.get("display_id_gaps",0),
                                         "kind":"client_canvas_jpeg", "independent_part_clock":True}
            atomic_json(folder/"session.json",manifest)
            if read_manifest(folder).get("stop_reason")=="disk_reserve":
                self.update(dict(state="complete",folder=str(folder),
                                 message="Disk reserve reached. Recording saved; free space before running export_session.py."))
                return
            self.update(dict(state="exporting",folder=str(folder)))
            export_csv(folder)
            if outputs["face_sample_seconds"]:
                self.update(dict(state="sampling"))
                result=export_face_samples(folder)
                self.update(dict(face_samples=result["samples"]))
            rendered=[]
            if outputs["render"]:
                self.update(dict(state="rendering"))
                mode=outputs["render_mode"]
                if mode in ("preview","both"):rendered.extend(render_session(folder,"preview"))
                if mode in ("full","both"):rendered.extend(render_session(folder,"full"))
            self.update(dict(state="complete",rendered_segments=len(rendered)))
        except Exception as exc:
            self.update(dict(state="error",message=str(exc)[:400]))
            try:self.close_display()
            except Exception:pass

    def request_stop(self):
        with self.lock:
            if self.state["state"] in ("starting","recording","reconnecting","stopping"):
                self.stop.set();self.state["state"]="stopping"

class LocalServer(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True
    def __init__(self,port,manager):
        self.limit=threading.BoundedSemaphore(12)
        self.manager=manager
        self.page=(HERE/"viewer.html").read_text(encoding="utf-8").replace(
            "<main>","<main>\n"+(HERE/"recorder_panel.html").read_text(encoding="utf-8"),1).encode()
        super().__init__(("127.0.0.1",port),Handler)
        self.origin=f"http://127.0.0.1:{self.server_port}"
    def process_request(self,request,address):
        if not self.limit.acquire(blocking=False):
            self.shutdown_request(request);return
        try:super().process_request(request,address)
        except BaseException:self.limit.release();raise
    def process_request_thread(self,request,address):
        try:super().process_request_thread(request,address)
        finally:self.limit.release()

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup();self.connection.settimeout(6)
    def log_message(self,*args):pass
    def reply(self,code,body=b"",kind="application/json"):
        self.send_response(code);self.send_header("Content-Type",kind)
        self.send_header("Cache-Control","no-store");self.send_header("Content-Length",str(len(body)))
        self.send_header("X-Content-Type-Options","nosniff")
        self.end_headers()
        if body:self.wfile.write(body)
    def obj(self,code,data):
        return self.reply(code,json.dumps(data,ensure_ascii=False).encode())
    def allowed_host(self):
        return self.headers.get("Host")==f"127.0.0.1:{self.server.server_port}"
    def do_GET(self):
        try:
            if not self.allowed_host():return self.obj(403,dict(error="Loopback host required"))
            path=urlsplit(self.path).path
            if path=="/":return self.reply(200,self.server.page,"text/html; charset=utf-8")
            if path=="/recorder/status":return self.obj(200,self.server.manager.snapshot())
            if path not in ("/frame","/status","/motion","/analysis"):return self.obj(404,dict(error="Unknown path"))
            try:
                client=self.server.manager.client
                if not client.token:return self.obj(401,dict(error="Pair device first"))
                with urlopen(Request(client.url+self.path,headers={"Authorization":"Bearer "+client.token}),timeout=4) as r:
                    body=r.read(8*1024**2+1)
                    if len(body)>8*1024**2:raise ValueError("Preview packet too large")
                    return self.reply(r.status,body,r.headers.get("Content-Type","application/octet-stream"))
            except HTTPError as exc:return self.obj(exc.code,dict(error="jrcore-edgeAI request failed"))
            except (OSError,ValueError):return self.obj(503,dict(error="jrcore-edgeAI unavailable"))
        except (BrokenPipeError,ConnectionResetError,TimeoutError):pass
    def do_POST(self):
        try:
            # Reject cross-site form/API actions and DNS rebinding; localhost only.
            if not self.allowed_host() or self.headers.get("Origin")!=self.server.origin:
                return self.obj(403,dict(error="Local same-origin request required"))
            if urlsplit(self.path).path=="/recorder/display":
                try:
                    if self.headers.get("Content-Type")!="image/jpeg":raise ValueError("JPEG required")
                    n=int(self.headers.get("Content-Length","0"))
                    if not 0<n<=2*1024*1024:raise ValueError("Invalid display size")
                    q=parse_qs(urlsplit(self.path).query)
                    fid=int(q["frame_id"][0]);ns=int(q["sensor_ns"][0])
                    if fid<1 or ns<1:raise ValueError("Invalid frame")
                    jpeg=self.rfile.read(n)
                    if len(jpeg)!=n:raise ValueError("Incomplete JPEG")
                    self.server.manager.capture_display(q["session"][0],fid,ns,jpeg)
                    return self.reply(204)
                except (ValueError,KeyError,IndexError,OSError) as exc:return self.obj(400,dict(error=str(exc)))
            if self.headers.get("Content-Type","").split(";")[0]!="application/json":
                return self.obj(415,dict(error="JSON required"))
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<=4096:raise ValueError("Invalid request length")
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):raise ValueError("Expected object")
                if self.path=="/recorder/start":
                    self.server.manager.start(data.get("segment_seconds"),data.get("render",False),data.get("consent"),
                        data.get("render_mode","both"),data.get("face_sample_seconds",0),data.get("face_sample_consent",False),data.get("display_capture",True))
                elif self.path=="/recorder/disconnect":self.server.manager.disconnect()
                elif self.path=="/recorder/pair":self.server.manager.pair(data.get("pin"))
                elif self.path=="/recorder/stop":self.server.manager.request_stop()
                else:return self.obj(404,dict(error="Unknown path"))
                return self.obj(200,self.server.manager.snapshot())
            except (ValueError,TypeError) as exc:return self.obj(400,dict(error=str(exc)))
        except (BrokenPipeError,ConnectionResetError,TimeoutError):pass

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://10.77.0.2:8000")
    p.add_argument("--root",type=Path,default=Path.home()/"JRMicroVision_Records")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--min-free-gib",type=float,default=2)
    p.add_argument("--no-open",action="store_true")
    a=p.parse_args()
    if not 0<a.port<65536 or not .5<=a.min_free_gib<=100:p.error("Invalid port or disk reserve")
    token=os.environ.get("MICROVISION_RECORD_TOKEN","")
    root=a.root.expanduser().resolve()
    manager=Manager(EdgeClient(a.url,token),root,int(a.min_free_gib*1024**3))
    server=LocalServer(a.port,manager)
    print("MicroVision laptop dashboard:",server.origin,flush=True)
    print("Recording folder:",root,flush=True)
    print("MP4 rendering:", "available" if manager.render_available else "optional: install Pillow and FFmpeg",flush=True)
    print("Face photo export:", "available with separate consent" if manager.photos_available else "optional: install Pillow",flush=True)
    if not a.no_open:webbrowser.open(server.origin)
    try:server.serve_forever(.2)
    except KeyboardInterrupt:pass
    finally:
        manager.request_stop();server.server_close()
        if manager.thread and manager.thread.is_alive():
            print("Finishing recording / postprocessing. Please wait.",flush=True)
            manager.thread.join()

if __name__=="__main__":main()
