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
from session_control import Pairing,Lease,Poweroff
from camera_control import read_state,parse_command
from tft_status import publish as publish_tft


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


class EthernetTraffic:
    """Rate from Linux eth0 network-device bytes, sampled in the status loop.

    Counters cover the entire dedicated Ethernet interface, not Wi-Fi or
    only MicroVision payloads. No sample is fabricated for mock or link down.
    """
    def __init__(self,path="/sys/class/net/eth0",mock=False,clock=time.monotonic):
        self.path=Path(path);self.mock=mock;self.clock=clock;self.previous=None
    def sample(self):
        result={"interface":"eth0","source":"linux_netdev_bytes","available":False}
        if self.mock:return dict(result,reason="mock")
        try:
            if int((self.path/"carrier").read_text())!=1:
                self.previous=None
                return dict(result,reason="link_down")
            rx=int((self.path/"statistics/rx_bytes").read_text())
            tx=int((self.path/"statistics/tx_bytes").read_text())
            if min(rx,tx)<0:raise ValueError("negative counter")
        except (OSError,ValueError):
            self.previous=None
            return dict(result,reason="unavailable")
        now=self.clock();previous=self.previous;self.previous=(now,rx,tx)
        if previous is None:return dict(result,reason="warming_up")
        at,old_rx,old_tx=previous;dt=now-at
        if not 0<dt<=5 or rx<old_rx or tx<old_tx:
            return dict(result,reason="counter_reset_or_gap")
        rx_bps=round(8*(rx-old_rx)/dt);tx_bps=round(8*(tx-old_tx)/dt)
        return dict(result,available=True,rx_bps=rx_bps,tx_bps=tx_bps,
                    total_bps=rx_bps+tx_bps,interval_s=round(dt,3))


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


def serve(cfg,stop,preview,archive,results,motion,stats,health,expression=None,record_gate=None,display_status=None,camera_commands=None,camera_state=None,audio=None):
    cache=Cache()
    audio_latest=None;audio_at=0.;audio_seq=0;audio_poll=0.
    camera_pending=0
    history=RecordHistory(cfg.record_buffer_mib*1024*1024) if cfg.recording_enabled else None
    lease=Lease(record_gate) if history is not None else None
    pairing=Pairing(cfg.record_pin,cfg.record_token) if lease else None
    poweroff=Poweroff(bool(getattr(cfg,"safe_shutdown",False) and lease and not cfg.mock))
    def clear_history():
        history.events.clear();history.bytes=0;history.sources.clear();history.evicted=0
    def descriptor():
        return dict(**history.snapshot(),resolution=[cfg.width,cfg.height],
            fps=cfg.fps,archive_fps=cfg.archive_fps,quality=cfg.quality,ai=cfg.ai,expression_enabled=cfg.expression_experiment,
            preview_frame=cache.latest[0] if cache.latest else 0,
            preview_resolution=[cfg.preview_width,cfg.preview_height],preview_quality=cfg.preview_quality,
            mesh_max_faces=cfg.mesh_max_faces,detector_preprocess=cfg.detector_preprocess,
            config={k:getattr(cfg,k) for k in ("fps","ai_fps","ai_pacing","face_grid","face_threshold","pose_threshold",
                "mesh_preprocess","mesh_presence","mesh_min_px","mesh_margin","mesh_overlap","mesh_workers","main_ring",
                "expression_fps","expression_min_px","expression_score_mode","motion_fps","motion_threshold","cv_threads","archive_fps","archive_jpeg_backend")},
            models={k:Path(getattr(cfg,k+"_model")).name for k in ("pose","face","mesh","expression")},
            version="edge-v0.6.5",mock=cfg.mock,lease_active=lease.active(),safe_shutdown=poweroff.enabled,archive_preview=lease.archive_preview,camera_controls=camera_commands is not None,camera=read_state(camera_state))
    page=Path(__file__).with_name("viewer.html").read_bytes()
    class Handler(BaseHTTPRequestHandler):
        protocol_version="HTTP/1.1"
        def setup(self):
            super().setup()
            self.connection.settimeout(4)
        def log_message(self,*args): pass
        def respond(self,code,data=b"",kind="application/octet-stream",keep=False):
            self.send_response(code)
            self.send_header("Content-Type",kind)
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Connection","keep-alive" if keep else "close")
            self.close_connection=not keep
            self.end_headers()
            if data: self.wfile.write(data)
        def authorized(self):
            return history is not None and hmac.compare_digest(self.headers.get("Authorization","").encode(),("Bearer "+cfg.record_token).encode())
        def do_POST(self):
            nonlocal camera_pending
            try:
                if history is None:return self.respond(503,b"recorder disabled","text/plain")
                if self.path not in ("/pair","/record/start","/record/stop","/control/shutdown","/camera/settings"):return self.respond(404,b"not found","text/plain")
                if self.path!="/pair" and not self.authorized():return self.respond(401,b"pairing required","text/plain")
                if self.headers.get("Content-Type","").split(";")[0]!="application/json":return self.respond(415,b"JSON required","text/plain")
                try:
                    n=int(self.headers.get("Content-Length","0"))
                    if not 0<n<=4096:raise ValueError("bad request size")
                    obj=json.loads(self.rfile.read(n))
                    if not isinstance(obj,dict):raise ValueError("object required")
                except (ValueError,TypeError):return self.respond(400,b"invalid JSON","text/plain")
                if self.path=="/pair":
                    code,key=pairing.attempt(obj.get("pin"))
                    if key is not None:return self.respond(200,encode_json({"token":key}),"application/json")
                    return self.respond(code,b"Invalid PIN or retry later","text/plain")
                if self.path=="/camera/settings":
                    if camera_commands is None:return self.respond(503,b"Camera controls unavailable","text/plain")
                    with cache.cv:
                        state=read_state(camera_state)
                        if state is None:return self.respond(503,b"Camera controls not ready","text/plain")
                        if lease.active() or poweroff.pending or state["ack_id"]<camera_pending:
                            return self.respond(409,b"Recording, shutdown or camera adjustment pending","text/plain")
                        try:action,settings=parse_command(state["capabilities"],obj)
                        except ValueError as exc:return self.respond(400,str(exc).encode(),"text/plain")
                        if action!="apply" and not state.get("profile_supported"):
                            return self.respond(503,b"Startup profile unavailable","text/plain")
                        if not state["capabilities"]:return self.respond(503,b"No supported camera controls","text/plain")
                        camera_pending=max(camera_pending,state["ack_id"])+1
                        camera_commands.put(camera_pending,time.monotonic_ns(),encode_json({"action":action} if action=="restore" else {"action":action,"settings":settings}))
                        reply=encode_json({"request_id":camera_pending})
                    return self.respond(200,reply,"application/json")
                if self.path=="/control/shutdown":
                    # Only the dedicated laptop link, paired bearer, explicit confirmation.
                    if self.client_address[0]!="10.77.0.1":
                        return self.respond(403,b"Dedicated Ethernet operator only","text/plain")
                    if obj!={"confirm":"poweroff"}:
                        return self.respond(400,b"Explicit poweroff confirmation required","text/plain")
                    with cache.cv:
                        state=read_state(camera_state)
                        if camera_pending and (state is None or state["ack_id"]<camera_pending):
                            return self.respond(409,b"Camera adjustment pending","text/plain")
                        code=poweroff.reserve(lease)
                    if code!=200:
                        return self.respond(code,b"Poweroff disabled, pending or recording active","text/plain")
                    result=poweroff.queue()
                    if result=="failed":
                        with cache.cv:poweroff.pending=False
                        return self.respond(503,b"Poweroff helper unavailable; install/check service","text/plain")
                    with cache.cv:
                        publish_tft(getattr(cfg,"tft_status_file",None),"shutdown" if result=="queued" else "shutdown_unknown")
                    # If the helper was queued, acknowledge before requesting coordinated
                    # worker exit. On uncertain timeout fail closed: no new recording.
                    try:
                        if result=="unknown":
                            return self.respond(504,b"Poweroff request status unknown; check jrcore-edgeAI","text/plain")
                        return self.respond(200,encode_json({"state":"queued","delay_s":15}),"application/json")
                    finally:
                        stop.set()
                with cache.cv:
                    if self.path=="/record/start":
                        archive_preview=obj.get("archive_preview",True)
                        if type(archive_preview) is not bool:return self.respond(400,b"archive_preview must be boolean","text/plain")
                        state=read_state(camera_state)
                        if camera_pending and (state is None or state["ack_id"]<camera_pending):
                            return self.respond(409,b"Camera adjustment pending","text/plain")
                        key=None if poweroff.pending else lease.begin(archive_preview)
                        if key:
                            clear_history()
                            cache.archive=None
                            data=encode_json(dict(**descriptor(),lease=key))
                        else:data=None
                    else:
                        if lease.renew(obj.get("lease")):
                            lease.finish();clear_history();cache.archive=None
                            data=b"{}"
                        else:data=None
                    cache.cv.notify_all()
                return self.respond(200,data,"application/json") if data is not None else self.respond(409,b"recorder lease unavailable","text/plain")
            except (BrokenPipeError,ConnectionResetError,TimeoutError):pass
        def do_GET(self):
            try: self.route()
            except (BrokenPipeError,ConnectionResetError,TimeoutError): pass
        def route(self):
            uri=urlsplit(self.path)
            if uri.path=="/camera/settings":
                if not self.authorized():return self.respond(401,b"pairing required","text/plain")
                with cache.cv:
                    state=read_state(camera_state)
                    if state is None:return self.respond(503,b"Camera controls not ready","text/plain")
                    data=encode_json(dict(**state,locked=lease.active() or poweroff.pending or state["ack_id"]<camera_pending))
                return self.respond(200,data,"application/json")
            if uri.path.startswith("/record/") or (history is not None and uri.path=="/archive"):
                if history is None: return self.respond(503,b"recorder disabled","text/plain")
                token=self.headers.get("Authorization","")
                if not hmac.compare_digest(token.encode(),("Bearer "+cfg.record_token).encode()):
                    return self.respond(401,b"recorder token required","text/plain")
                if uri.path=="/record/info":
                    with cache.cv:data=encode_json(descriptor())
                    return self.respond(200,data,"application/json")
                if uri.path=="/record/next":
                    query=parse_qs(uri.query)
                    try: cursor=int(query.get("after",["-1"])[0])
                    except ValueError: return self.respond(400,b"bad cursor","text/plain")
                    if cursor<0 or query.get("run",[""])[0]!=history.run_id:
                        return self.respond(409,b"recorder run/cursor mismatch","text/plain")
                    key=query.get("lease",[""])[0]
                    with cache.cv:
                        valid=lease.renew(key)
                        future=cursor>history.latest
                        deadline=time.monotonic()+1
                        event=history.after(cursor)
                        while valid and not future and not event and not stop.is_set() and time.monotonic()<deadline:
                            cache.cv.wait(max(0,deadline-time.monotonic()))
                            valid=lease.renew(key)
                            event=history.after(cursor)
                    if not valid:return self.respond(409,b"recorder lease expired","text/plain")
                    if future: return self.respond(409,b"cursor ahead","text/plain")
                    if event is None: return self.respond(204,keep=True)
                    hdr,payload=event
                    prefix=event_header(hdr)
                    self.send_response(200)
                    self.send_header("Content-Type","application/octet-stream")
                    self.send_header("Cache-Control","no-store")
                    self.send_header("Content-Length",str(len(prefix)+len(payload)))
                    self.send_header("Connection","keep-alive")
                    self.close_connection=False
                    self.end_headers()
                    self.wfile.write(prefix);self.wfile.write(payload)
                    return
                if uri.path!="/archive": return self.respond(404,b"not found","text/plain")
            if uri.path=="/": return self.respond(200,page,"text/html; charset=utf-8")
            if history is not None and uri.path in ("/frame","/status","/motion","/analysis") and not self.authorized():
                # Allow local Pi diagnostics only, never remote live data without pairing.
                if self.client_address[0] not in (cfg.host,"127.0.0.1"):
                    return self.respond(401,b"pair laptop first","text/plain")
            if uri.path=="/audio":
                # The waveform is derived from live microphone samples; require paired authorization.
                if not self.authorized() and self.client_address[0] not in (cfg.host,"127.0.0.1"):
                    return self.respond(401,b"pair laptop first","text/plain")
                with cache.cv:
                    value=audio_latest if audio_latest is not None and time.monotonic()-audio_at<.8 else {"state":"waiting" if audio is not None else "off"}
                    data=encode_json(value)
                return self.respond(200,data,"application/json")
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
    ethernet=EthernetTraffic(mock=cfg.mock)
    expr_latest=None;expr_last=0;status_seq=0;display_seq=0
    stage_history=deque(maxlen=31)
    record_since=None;last_lease=None
    try:
        while not stop.is_set():
            start=time.monotonic()
            with cache.cv:
                active=lease.active() if lease else False
                if lease and not active and history.events:
                    clear_history();cache.archive=None
            items=[s.get(before) if i!=1 or lease is None or active else None
                   for i,(s,before) in enumerate(zip((preview,archive,results,motion),last))]
            with cache.cv:
                active=lease.active() if lease else False
                for i,item in enumerate(items):
                    if item:
                        last[i]=item[0]
                        if i==0: cache.add_preview(item)
                        elif i==1: cache.archive=item
                        elif i==2: cache.add_result(item)
                        else: cache.motion=json.loads(item[2])
                        if active and (i!=0 or lease.archive_preview):
                            history.publish(("preview","video","analysis","motion")[i],item[0],item[1],item[2])
                if history is not None and expression is not None:
                    expr=expression.get(expr_last)
                    if expr is not None:
                        expr_last=expr[0];expr_latest=json.loads(expr[2])
                        if active:history.publish("expression",expr[0],expr[1],expr[2])
                        cache.cv.notify_all()
                if any(items): cache.cv.notify_all()
            health.update(elapsed=time.monotonic()-start)
            now=time.monotonic()
            if audio is not None and now-audio_poll>=.05:
                audio_poll=now
                item=audio.get(audio_seq)
                if item:
                    audio_seq=item[0]
                    try:
                        value=json.loads(item[2])
                        if isinstance(value,dict):
                            with cache.cv:audio_latest=value;audio_at=now
                    except (ValueError,TypeError):pass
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
                system["ethernet"]=ethernet.sample()
                if system["cpu_percent"]:
                    mean=sum(system["cpu_percent"].values())/len(system["cpu_percent"])
                    cpu_history.append(mean)
                    system["cpu_avg_30_samples"]=round(sum(cpu_history)/len(cpu_history),1)
                    system["cpu_peak_30_samples"]=round(max(cpu_history),1)
                with cache.cv:
                    cache.status=dict(version="edge-v0.6.5",camera=read_state(camera_state),safe_shutdown=poweroff.enabled,recording_enabled=history is not None,audio_enabled=audio is not None,expression_enabled=expression is not None,expression=expr_latest,sample_monotonic_s=now,ai_pacing=cfg.ai_pacing,detector_preprocess=cfg.detector_preprocess,face_grid=cfg.face_grid,mock=cfg.mock,ai=cfg.ai,archive_enabled=not cfg.no_archive and (lease is None or lease.active()),archive_fps=cfg.archive_fps,archive_backend=cfg.archive_jpeg_backend,recording_active=lease.active() if lease else False,mesh_preprocess=cfg.mesh_preprocess if cfg.ai=="mesh" else None,mesh_overlap=cfg.mesh_overlap,mesh_workers=cfg.mesh_workers if cfg.mesh_overlap else 0,
                        resolution=[cfg.width,cfg.height],preview=[cfg.preview_width,cfg.preview_height],
                        stages=snap,system=system,paired_frame=cache.pair[0][0] if cache.pair else None,
                        analysis=cache.analysis_summary)
                    if lease is not None and lease.active():
                        status_seq+=1
                        # Keep model samples in their own event stream, no repeated score snapshots.
                        record_status=dict(cache.status)
                        if expr_latest is not None:
                            record_status["expression"]={k:v for k,v in expr_latest.items() if k!="results"}
                        record_status["record_buffer"]=history.snapshot()
                        history.publish("telemetry",status_seq,None,encode_json(record_status))
                        cache.cv.notify_all()
                if getattr(cfg,"tft_status_file",None):
                    with cache.cv:
                        if not poweroff.pending:
                            current_lease=lease.id if lease and lease.active() else None
                            if current_lease!=last_lease:
                                record_since=now if current_lease else None
                                last_lease=current_lease
                            publish_tft(cfg.tft_status_file,"live",dict(pin=cfg.record_pin,host=cfg.host,
                                recording=current_lease is not None,record_since=record_since,
                                temp=system.get("temperature_c"),cpu=system.get("cpu_avg_30_samples"),
                                capture=snap["capture"].get("fps"),ai=snap.get("hailo",{}).get("fps"),
                                ram=system.get("ram_used_mib"),ram_total=system.get("ram_total_mib"),
                                ethernet=system.get("ethernet",{}),resolution=[cfg.width,cfg.height],
                                fps=cfg.fps,ai_mode=cfg.ai,mock=cfg.mock,
                                audio=dict(level_db=audio_latest.get("rms_dbfs"),state="live") if audio_latest and audio_latest.get("state")=="live" and now-audio_at<.8 else {}))
                if display_status is not None:
                    display_seq+=1
                    compact=dict(recording=cache.status["recording_active"],temp=system.get("temperature_c"),
                         cpu=system.get("cpu_avg_30_samples"),capture=snap["capture"].get("fps"),
                         ai=snap.get("hailo",{}).get("fps"),archive=snap.get("jpeg4k",{}).get("fps"),
                         ram=system.get("ram_used_mib"),throttled=None,ethernet=system.get("ethernet",{}))
                    display_status.put(display_seq,time.monotonic_ns(),encode_json(compact))
                last_status=now; last_stats=snap
            stop.wait(.005)
    finally:
        with cache.cv: cache.cv.notify_all()
        server.shutdown(); server.server_close(); thread.join(timeout=2)
