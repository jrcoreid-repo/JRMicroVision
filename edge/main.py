#!/usr/bin/env python3
"""JR MicroVision Edge. Launch with system Python on Raspberry Pi."""
import argparse
import multiprocessing as mp
import os
import signal
import secrets
import sys
import time

# Avoid OpenMP/BLAS oversubscription before importing numerical modules.
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

from shared import Slot, Stats, FrameRing
from workers import capture, encode, motion
from inference import inference, POSE, FACE, MESH
from server import serve
from expression import expression_worker,MODEL as EXPRESSION_MODEL


def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host",default="10.77.0.2")
    p.add_argument("--port",type=int,default=8000)
    p.add_argument("--width",type=int,default=3840)
    p.add_argument("--height",type=int,default=2160)
    p.add_argument("--preview-width",type=int,default=1280)
    p.add_argument("--preview-height",type=int,default=720)
    p.add_argument("--fps",type=float,default=15)
    p.add_argument("--quality",type=int,default=80)
    p.add_argument("--preview-quality",type=int,default=75)
    p.add_argument("--cv-threads",type=int,default=1)
    p.add_argument("--ai",choices=["off","pose","both","mesh"],default="off")
    p.add_argument("--ai-fps",type=float,default=15)
    p.add_argument("--ai-pacing",choices=["camera","legacy"],default="camera",help="Camera-paced at full rate or v0.3.3 software throttle/polling control")
    p.add_argument("--detector-preprocess",choices=["rgb","yuv"],default="rgb",help="Opt-in YUV-first resize before RGB conversion for full-frame detectors")
    p.add_argument("--face-grid",type=int,choices=[1,2],default=1,help="1=global; 2=global + overlapping 2x2 exact-frame 4K face tiles (mesh mode only)")
    p.add_argument("--pose-model",default=POSE)
    p.add_argument("--face-model",default=FACE)
    p.add_argument("--mesh-model",default=MESH)
    p.add_argument("--mesh-overlap",action="store_true",help="Opt-in face-first CPU mesh preprocessing overlapping pose inference")
    p.add_argument("--mesh-workers",type=int,default=2,help="CPU-only mesh preprocessing threads when overlap is enabled (1-4)")
    p.add_argument("--mesh-preprocess",choices=["staged","yuv","rgb"],default="staged",help="Staged integer AREA, direct YUV-first or legacy RGB-first crop processing")
    p.add_argument("--mesh-presence",type=float,default=.5)
    p.add_argument("--mesh-max-faces",type=int,default=8,help="Per-frame mesh budget, 1-64; other faces retain SCRFD points")
    p.add_argument("--mesh-min-px",type=int,default=48,help="Minimum face short side in 4K source pixels")
    p.add_argument("--no-head-pose",action="store_true",help="Disable CPU head pose in mesh mode")
    p.add_argument("--head-pose-hfov",type=float,default=70.,help="Approximate horizontal FOV in degrees; measure for your lens")
    p.add_argument("--head-pose-calibration",default=None,help="Optional JSON camera matrix/distortion at archive resolution")
    p.add_argument("--mesh-margin",type=float,default=1.35)
    p.add_argument("--main-ring",type=int,default=4,help="4K history slots in mesh mode")
    p.add_argument("--expression-experiment",action="store_true",help="Opt-in CPU visual-expression model experiment (not emotion inference)")
    p.add_argument("--expression-model",default=EXPRESSION_MODEL)
    p.add_argument("--expression-fps",type=float,default=3,help="Total face classification attempts per second, shared across tracks")
    p.add_argument("--expression-min-px",type=int,default=96)
    p.add_argument("--expression-score-mode",choices=["auto","logits","probabilities"],default="auto")
    p.add_argument("--safe-shutdown",action="store_true",help="Enable paired poweroff via installed jrcore-poweroff.service (private Ethernet only)")
    p.add_argument("--camera-profile",default=None,help="Optional device-local startup calibration path; mock writes only when explicitly set")
    p.add_argument("--recording-enabled",action="store_true",help="Opt-in transient archive history for an authorized laptop recorder")
    p.add_argument("--archive-fps",type=float,default=None,help="Archive 4K rate cap (recording default 10, legacy default camera FPS)")
    p.add_argument("--archive-jpeg-backend",choices=["opencv","yuv"],default="opencv",help="Experimental direct I420 JPEG (requires simplejpeg; verify colors)")
    p.add_argument("--audio-usb",action="store_true",help="Enable native USB audio waveform/level preview (no recording yet)")
    p.add_argument("--tft-status-file",default=None,help="Private local TFT mailbox; display runs independently")
    p.add_argument("--oled",choices=["off","mock","ssd1306","sh1106"],default="off")
    p.add_argument("--oled-bus",type=int,default=1)
    p.add_argument("--oled-address",type=lambda s:int(s,0),default=0x3c)
    p.add_argument("--record-buffer-mib",type=int,default=128,help="Recorder history byte budget, 16-256 MiB")
    p.add_argument("--no-archive",action="store_true",help="Skip 4K JPEG encoding (still acquire 4K for face crops)")
    p.add_argument("--pose-threshold",type=float,default=.35)
    p.add_argument("--face-threshold",type=float,default=.5)
    p.add_argument("--motion-fps",type=float,default=5)
    p.add_argument("--motion-threshold",type=int,default=14)
    p.add_argument("--mock",action="store_true",help="Synthetic camera; no Hailo")
    p.add_argument("--duration",type=float,default=0,help="Stop after N seconds; 0 means unlimited")
    a=p.parse_args()
    if a.archive_fps is None:a.archive_fps=min(10,a.fps) if a.recording_enabled else a.fps
    if not (32<=a.preview_width<=a.width<=3840 and 18<=a.preview_height<=a.height<=2160
            and a.width%2==a.height%2==a.preview_width%2==a.preview_height%2==0
            and a.width*a.preview_height==a.height*a.preview_width
            and 0<a.fps<=15 and 0<a.ai_fps<=a.fps and 0<a.motion_fps<=a.fps
            and 1<=a.quality<=100 and 1<=a.preview_quality<=100
            and 1<=a.cv_threads<=4 and 0<a.port<65536 and a.duration>=0
            and 0<a.pose_threshold<=1 and 0<a.face_threshold<=1 and 1<=a.motion_threshold<=255
            and 20<=a.head_pose_hfov<=150
            and 0<a.mesh_presence<=1 and 1<=a.mesh_max_faces<=64
            and 1<=a.mesh_workers<=4 and (not a.mesh_overlap or a.ai=="mesh")
            and (a.face_grid==1 or a.ai=="mesh")
            and 16<=a.mesh_min_px<=512 and 1<=a.mesh_margin<=2 and 2<=a.main_ring<=8
            and 0<a.expression_fps<=10 and 48<=a.expression_min_px<=512
            and 16<=a.record_buffer_mib<=256 and 0<a.archive_fps<=a.fps
            and 0<=a.oled_bus<=32 and 0x08<=a.oled_address<=0x77
            and (not a.recording_enabled or not a.no_archive)
            and (not a.expression_experiment or (a.ai=="mesh" and (a.no_archive or a.recording_enabled) and not a.mock))
            and not (a.mock and a.ai!="off")
            and (not a.safe_shutdown or (a.recording_enabled and not a.mock and a.host=="10.77.0.2"))):
        p.error("Invalid dimensions/aspect, frame rate, quality, thread or model settings")
    a.record_token=secrets.token_urlsafe(24) if a.recording_enabled else None
    a.record_pin=f"{secrets.randbelow(1_000_000):06d}" if a.recording_enabled else None
    return a


def run(cfg):
    if getattr(cfg,"tft_status_file",None):
        from tft_status import publish
        publish(cfg.tft_status_file,"initializing",dict(pin=cfg.record_pin,host=cfg.host))
    ctx=mp.get_context("spawn")
    stop=ctx.Event()
    record_gate=ctx.Event() if cfg.recording_enabled else None
    display_status=Slot(ctx,16*1024) if cfg.oled!="off" else None
    audio=Slot(ctx,32*1024) if getattr(cfg,"audio_usb",False) else None
    camera_commands=Slot(ctx,4096) if cfg.recording_enabled else None
    camera_state=Slot(ctx,16*1024) if cfg.recording_enabled else None
    main=(FrameRing(ctx,cfg.width*cfg.height*3//2,cfg.main_ring) if cfg.ai=="mesh"
          else Slot(ctx,cfg.width*cfg.height*3//2))
    low=Slot(ctx,cfg.preview_width*cfg.preview_height*3//2)
    archive=Slot(ctx,1 if cfg.no_archive else cfg.width*cfg.height*3)
    preview=Slot(ctx,cfg.preview_width*cfg.preview_height*3)
    predictions=Slot(ctx,2*1024*1024)
    heat=Slot(ctx,128*1024)
    expression=Slot(ctx,256*1024) if cfg.expression_experiment else None
    names=["capture","preview","motion","network"]
    if not cfg.no_archive: names.append("jpeg4k")
    if display_status is not None:names.append("oled")
    if cfg.ai!="off": names.append("hailo")
    if expression is not None: names.append("expression")
    if audio is not None:names.append("audio")
    stats={name:Stats(ctx) for name in names}
    jobs=[
        ("capture",capture,(cfg,stop,main,low,stats["capture"],camera_commands,camera_state)),
        ("preview",encode,(cfg,stop,low,preview,stats["preview"],True)),
        ("motion",motion,(cfg,stop,low,heat,stats["motion"])),
    ]
    if not cfg.no_archive: jobs.append(("jpeg4k",encode,(cfg,stop,main,archive,stats["jpeg4k"],False,record_gate)))
    if cfg.ai!="off": jobs.append(("hailo",inference,(cfg,stop,low,predictions,stats["hailo"],main)))
    if expression is not None: jobs.append(("expression",expression_worker,(cfg,stop,main,predictions,expression,stats["expression"])))
    if audio is not None:
        from audio_usb import worker as audio_worker
        jobs.append(("audio",audio_worker,(cfg,stop,audio,stats["audio"])))
    jobs.append(("network",serve,(cfg,stop,preview,archive,predictions,heat,stats,stats["network"],expression,record_gate,display_status,camera_commands,camera_state,audio)))
    if display_status is not None:
        from oled_worker import oled_worker
        jobs.append(("oled",oled_worker,(cfg,stop,display_status,stats["oled"])))
    processes=[]
    # Let the parent coordinate shutdown, without interrupting children holding locks.
    def shutdown(*_): stop.set()
    signal.signal(signal.SIGINT,shutdown)
    signal.signal(signal.SIGTERM,shutdown)
    start=time.monotonic()
    code=0
    try:
        for name,fn,args in jobs:
            process=ctx.Process(name=name,target=fn,args=args)
            process.start(); processes.append(process)
        print(f"JR MicroVision jrcore-edgeAI | http://{cfg.host}:{cfg.port} | AI={cfg.ai} | mock={cfg.mock}",flush=True)
        if cfg.recording_enabled:
            print("MicroVision pairing PIN: "+cfg.record_pin,flush=True)
        while not stop.wait(.25):
            for process in processes:
                if process.exitcode is not None:
                    print(f"Worker {process.name} exited: {process.exitcode}",file=sys.stderr,flush=True)
                    code=1; stop.set(); break
            now=time.monotonic()
            if now-start>30 and not stop.is_set():
                for name,s in stats.items():
                    age=s.snapshot()["age_s"]
                    if age is None or age>15:
                        print(f"Worker {name} stalled (age {age})",file=sys.stderr,flush=True)
                        code=1; stop.set(); break
            if cfg.duration and now-start>=cfg.duration: stop.set()
    finally:
        stop.set()
        # Shared shutdown budget; only terminate workers that fail to exit.
        deadline=time.monotonic()+6
        for p in processes: p.join(max(0,deadline-time.monotonic()))
        for p in processes:
            if p.is_alive(): p.terminate(); code=1
        for p in processes:
            p.join(2)
            if p.is_alive(): p.kill(); p.join()
            if p.exitcode not in (0,None): code=1
        print("jrcore-edgeAI stopped",flush=True)
    return code


if __name__=="__main__":
    sys.exit(run(arguments()))
