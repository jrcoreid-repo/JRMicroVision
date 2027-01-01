"""Bounded local HTTP service; matched JPEG and pose/face metadata in one packet."""
from collections import OrderedDict,deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Condition, BoundedSemaphore, Thread
from urllib.parse import urlsplit, parse_qs
import json
import hmac
import struct
import time
from shared import encode_json
from record_protocol import RecordHistory,event_header


def cpu_ticks():
    rows={}
    try:
        for line in Path("/proc/stat").read_text().splitlines():
            fields=line.split()
            if fields[0].startswith("cpu") and fields[0][3:].isdigit():
                numbers=list(map(int,fields[1:9]))
                rows[fields[0]]=(sum(numbers),numbers[3]+numbers[4])
    except OSError: pass
    return rows


def sysmetrics(previous):
    now=cpu_ticks()
    loads={}
    for k,(total,idle) in now.items():
        if k in previous:
            dt=total-previous[k][0]
            if dt>0: loads[k]=round(100*(1-(idle-previous[k][1])/dt),1)
    result={"cpu_percent":loads}
    try:
        mem=dict((x.split(":")[0],int(x.split()[1])) for x in Path("/proc/meminfo").read_text().splitlines() if len(x.split())>=2)
        result["ram_total_mib"]=round(mem["MemTotal"]/1024)
        result["ram_used_mib"]=round((mem["MemTotal"]-mem["MemAvailable"])/1024)
    except (OSError,ValueError,KeyError): pass
    try: result["temperature_c"]=round(int(Path("/sys/class/thermal/thermal_zone0/temp").read_text())/1000,1)
    except (OSError,ValueError): pass
    return result,now


class Cache:
    def __init__(self):
        self.cv=Condition()
        self.frames=OrderedDict()
        self.results=OrderedDict()
        self.latest=None; self.archive=None; self.pair=None
        self.motion=None; self.status={}; self.analysis=None; self.analysis_summary=None
        self.pair_at=0.

    def add_preview(self,frame):
        self.latest=frame
        self.frames[frame[0]]=frame
        self.match(frame[0])
        while len(self.frames)>24: self.frames.popitem(last=False)

    def add_result(self,frame):
        data=json.loads(frame[2])
        # A result may only be associated with its own packet identity.
        if data.get("frame_id")!=frame[0] or data.get("sensor_ns")!=frame[1]:
            raise ValueError("analysis frame identity mismatch")
        self.results[frame[0]]=data
        self.analysis=frame
        self.analysis_summary={key:data.get(key) for key in
            ("frame_id","timings_ms","rolling_ms","mesh_counts","inference_ms","mesh_preprocess_mode","mesh_overlap","mesh_workers","face_detection","face_grid","detector_preprocess")}
        self.match(frame[0])
        while len(self.results)>24: self.results.popitem(last=False)

    def match(self,seq):
        if (seq in self.frames and seq in self.results
            and self.frames[seq][1]==self.results[seq]["sensor_ns"]
            and (self.pair is None or seq>self.pair[0][0])):
            self.pair=(self.frames[seq],self.results[seq])
            self.pair_at=time.monotonic()

    def pick(self,after,archive,ai):
        if archive: return (self.archive,None) if self.archive and self.archive[0]>after else None
        if ai and self.pair and time.monotonic()-self.pair_at<.8:
            return self.pair if self.pair[0][0]>after else None
        return (self.latest,None) if self.latest and self.latest[0]>after else None


def packet(frame, metadata):
    seq,ts,jpeg=frame
    header=encode_json(dict(frame_id=seq,sensor_ns=ts,analysis=metadata))
    return struct.pack("<I",len(header))+header+jpeg


class BoundedHTTP(ThreadingHTTPServer):
    daemon_threads=True
    allow_reuse_address=True
    def __init__(self,address,handler):
        self.limit=BoundedSemaphore(8)
        super().__init__(address,handler)
    def process_request(self,request,address):
        if not self.limit.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try: super().process_request(request,address)
        except BaseException:
            self.limit.release(); raise
    def process_request_thread(self,request,address):
        try: super().process_request_thread(request,address)
        finally: self.limit.release()


def serve(cfg,stop,preview,archive,results,motion,stats,health,expression=None):
    cache=Cache()
    history=RecordHistory(cfg.record_buffer_mib*1024*1024) if cfg.recording_enabled else None
    page=Path(__file__).with_name("viewer.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(4)
        def log_message(self,*args): pass
        def respond(self,code,data=b"",kind="application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type",kind)
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            if data: self.wfile.write(data)
        def do_GET(self):
            try: self.route()
            except (BrokenPipeError,ConnectionResetError,TimeoutError): pass
        def route(self):
            uri=urlsplit(self.path)
            if uri.path.startswith("/record/") or (history is not None and uri.path=="/archive"):
                if history is None: return self.respond(503,b"recorder disabled","text/plain")
                token=self.headers.get("Authorization","")
                if not hmac.compare_digest(token.encode(),("Bearer "+cfg.record_token).encode()):
                    return self.respond(401,b"recorder token required","text/plain")
                if uri.path=="/record/info":
                    with cache.cv:
                        data=encode_json(dict(**history.snapshot(),resolution=[cfg.width,cfg.height],
                            fps=cfg.fps,quality=cfg.quality,ai=cfg.ai,expression_enabled=cfg.expression_experiment,
                            preview_frame=cache.latest[0] if cache.latest else 0,
                            preview_resolution=[cfg.preview_width,cfg.preview_height],preview_quality=cfg.preview_quality,
                            mesh_max_faces=cfg.mesh_max_faces,detector_preprocess=cfg.detector_preprocess,
                            config={k:getattr(cfg,k) for k in ("fps","ai_fps","ai_pacing","face_grid",
                                "face_threshold","pose_threshold","mesh_preprocess","mesh_presence","mesh_min_px",
                                "mesh_margin","mesh_overlap","mesh_workers","main_ring","expression_fps",
                                "expression_min_px","expression_score_mode","motion_fps","motion_threshold","cv_threads")},
                            models={k:Path(getattr(cfg,k+"_model")).name for k in ("pose","face","mesh","expression")},
                            version="edge-v0.5.1",mock=cfg.mock))
                    return self.respond(200,data,"application/json")
                if uri.path=="/record/next":
                    query=parse_qs(uri.query)
                    try: cursor=int(query.get("after",["-1"])[0])
                    except ValueError: return self.respond(400,b"bad cursor","text/plain")
                    if cursor<0 or query.get("run",[""])[0]!=history.run_id:
                        return self.respond(409,b"recorder run/cursor mismatch","text/plain")
                    with cache.cv:
                        future=cursor>history.latest
                        deadline=time.monotonic()+1
                        event=history.after(cursor)
                        while not future and not event and not stop.is_set() and time.monotonic()<deadline:
                            cache.cv.wait(max(0,deadline-time.monotonic()))
                            event=history.after(cursor)
                    if future: return self.respond(409,b"cursor ahead","text/plain")
                    if event is None: return self.respond(204)
                    hdr,payload=event
                    prefix=event_header(hdr)
                    self.send_response(200)
                    self.send_header("Content-Type","application/octet-stream")
                    self.send_header("Cache-Control","no-store")
                    self.send_header("Content-Length",str(len(prefix)+len(payload)))
                    self.end_headers()
                    self.wfile.write(prefix);self.wfile.write(payload)
                    return
                if uri.path!="/archive": return self.respond(404,b"not found","text/plain")
            if uri.path=="/": return self.respond(200,page,"text/html; charset=utf-8")
            if uri.path=="/status":
                with cache.cv: data=encode_json(cache.status)
                return self.respond(200,data,"application/json")
            if uri.path=="/motion":
                with cache.cv: data=encode_json(cache.motion)
                return self.respond(200,data,"application/json")
            if uri.path not in ("/frame","/archive","/analysis"): return self.respond(404,b"not found","text/plain")
            try: after=max(0,int(parse_qs(uri.query).get("after",["0"])[0]))
            except ValueError: return self.respond(400,b"bad after","text/plain")
            is_archive=uri.path=="/archive"
            if is_archive and cfg.no_archive: return self.respond(503,b"archive encoding disabled","text/plain")
            if uri.path=="/analysis":
                with cache.cv:
                    deadline=time.monotonic()+1
                    while (not cache.analysis or cache.analysis[0]<=after) and not stop.is_set() and time.monotonic()<deadline:
                        cache.cv.wait(max(0,deadline-time.monotonic()))
                    result=cache.analysis
                if not result or result[0]<=after: return self.respond(204)
                return self.respond(200,result[2],"application/json")
            with cache.cv:
                deadline=time.monotonic()+1
                value=cache.pick(after,is_archive,cfg.ai!="off")
                while not value and not stop.is_set() and time.monotonic()<deadline:
                    cache.cv.wait(max(0,deadline-time.monotonic()))
                    value=cache.pick(after,is_archive,cfg.ai!="off")
            if not value: return self.respond(204)
            self.respond(200,packet(*value))

    server=BoundedHTTP((cfg.host,cfg.port),Handler)
    thread=Thread(target=server.serve_forever,kwargs={"poll_interval":.1},daemon=True)
    thread.start()
    last=[0]*4; last_status=0.; last_stats={}; previous_cpu=cpu_ticks()
    cpu_history=deque(maxlen=30)
    expr_latest=None;expr_last=0;status_seq=0
    stage_history=deque(maxlen=31)
    try:
        while not stop.is_set():
            start=time.monotonic()
            items=[s.get(before) for s,before in zip((preview,archive,results,motion),last)]
            with cache.cv:
                for i,item in enumerate(items):
                    if item:
                        last[i]=item[0]
                        if i==0: cache.add_preview(item)
                        elif i==1: cache.archive=item
                        elif i==2: cache.add_result(item)
                        else: cache.motion=json.loads(item[2])
                        if history is not None:
                            history.publish(("preview","video","analysis","motion")[i],item[0],item[1],item[2])
                if history is not None and expression is not None:
                    expr=expression.get(expr_last)
                    if expr is not None:
                        expr_last=expr[0];expr_latest=json.loads(expr[2])
                        history.publish("expression",expr[0],expr[1],expr[2])
                        cache.cv.notify_all()
                if any(items): cache.cv.notify_all()
            health.update(elapsed=time.monotonic()-start)
            now=time.monotonic()
            if now-last_status>=1:
                if expression is not None and history is None:
                    expr=expression.get(expr_last)
                    if expr is not None:
                        expr_last=expr[0];expr_latest=json.loads(expr[2])
                snap={name:s.snapshot() for name,s in stats.items()}
                dt=now-last_status
                if last_stats:
                    for name,s in snap.items():
                        s["fps"]=round((s["count"]-last_stats[name]["count"])/dt,2)
                        s["mbps"]=round((s["bytes"]-last_stats[name]["bytes"])*8/1e6/dt,2)
                stage_history.append((now,{name:s["count"] for name,s in snap.items()}))
                if len(stage_history)>1:
                    old_time,old_counts=stage_history[0]
                    for name,s in snap.items():
                        s["fps_sustained"]=round((s["count"]-old_counts[name])/(now-old_time),2)
                        s["fps_window_s"]=round(now-old_time,2)
                system,previous_cpu=sysmetrics(previous_cpu)
                if system["cpu_percent"]:
                    mean=sum(system["cpu_percent"].values())/len(system["cpu_percent"])
                    cpu_history.append(mean)
                    system["cpu_avg_30_samples"]=round(sum(cpu_history)/len(cpu_history),1)
                    system["cpu_peak_30_samples"]=round(max(cpu_history),1)
                with cache.cv:
                    cache.status=dict(version="edge-v0.5.1",recording_enabled=history is not None,expression_enabled=expression is not None,expression=expr_latest,sample_monotonic_s=now,ai_pacing=cfg.ai_pacing,detector_preprocess=cfg.detector_preprocess,face_grid=cfg.face_grid,mock=cfg.mock,ai=cfg.ai,archive_enabled=not cfg.no_archive,mesh_preprocess=cfg.mesh_preprocess if cfg.ai=="mesh" else None,mesh_overlap=cfg.mesh_overlap,mesh_workers=cfg.mesh_workers if cfg.mesh_overlap else 0,
                        resolution=[cfg.width,cfg.height],preview=[cfg.preview_width,cfg.preview_height],
                        stages=snap,system=system,paired_frame=cache.pair[0][0] if cache.pair else None,
                        analysis=cache.analysis_summary)
                    if history is not None:
                        status_seq+=1
                        # Keep model samples in their own event stream, no repeated score snapshots.
                        record_status=dict(cache.status)
                        if expr_latest is not None:
                            record_status["expression"]={k:v for k,v in expr_latest.items() if k!="results"}
                        record_status["record_buffer"]=history.snapshot()
                        history.publish("telemetry",status_seq,None,encode_json(record_status))
                        cache.cv.notify_all()
                last_status=now; last_stats=snap
            stop.wait(.005)
    finally:
        with cache.cv: cache.cv.notify_all()
        server.shutdown(); server.server_close(); thread.join(timeout=2)
