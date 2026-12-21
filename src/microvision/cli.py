import argparse
import csv
import hashlib
import platform
from importlib.metadata import version, PackageNotFoundError
import json
import math
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
from . import __version__

ROOT=Path(__file__).resolve().parents[2]

def args_parser():
    p=argparse.ArgumentParser(description="JR-CORE MicroVision PoC: annotate local video, record throughput")
    p.add_argument("--input",required=True,help="Local MP4/MOV/AVI; do not commit student footage")
    p.add_argument("--output",default=None,help="New output directory (must not exist)")
    p.add_argument("--config",default=str(ROOT/"configs/default.json"))
    p.add_argument("--device",choices=["cpu","cuda"])
    p.add_argument("--model",choices=["rtmo","rtmpose","wholebody"])
    p.add_argument("--quality",choices=["lightweight","balanced","performance"])
    p.add_argument("--max-seconds",type=float,default=None,help="Limit clip length for affordable experiments")
    p.add_argument("--fps",type=float,default=None,help="Override source FPS only when necessary")
    p.add_argument("--max-subjects",type=int,default=None,help="Limit focused tracks; 0 = all tracks")
    p.add_argument("--focus-grace-seconds",type=float,default=None,help="How long a missing ID reserves its display slot before replacement")
    p.add_argument("--max-missing-seconds",type=float,default=None,help="Geometric association lifetime during missed detection; longer can increase ID switches")
    p.add_argument("--lock-subjects",action=argparse.BooleanOptionalAction,default=None,help="Never replace focused IDs after they disappear")
    p.add_argument("--show-head",action=argparse.BooleanOptionalAction,default=None,help="Display observable head position and 2D eye-line roll")
    p.add_argument("--show-face-landmarks", action=argparse.BooleanOptionalAction, default=None, help="Draw visible facial points only with wholebody; never identifies faces")
    p.add_argument("--hourly-cost",type=float,default=None,help="Optional USD/hour estimate for the measured processing loop (not actual billed cost)")
    p.add_argument("--no-h264",action="store_true",help="Skip optional final H.264 conversion")
    p.add_argument("--smoke",action="store_true",help="Test rendering and CSV using synthetic keypoints, not AI predictions")
    p.add_argument("--smoke-dropouts",action="store_true",help="Four synthetic subjects with individual and total detection dropouts; implies --smoke")
    return p

def synthetic_detections(frame, fi, fps):
    from .tracker import make_detection
    h,w=frame.shape[:2]
    shape=np.array([[0,-.33],[-.025,-.35],[.025,-.35],[-.06,-.33],[.06,-.33],
        [-.12,-.18],[.12,-.18],[-.19,-.04],[.19,-.04],[-.2,.09],[.2,.09],
        [-.08,.04],[.08,.04],[-.09,.22],[.09,.22],[-.09,.42],[.09,.42]])
    out=[]
    for i in range(2):
        p=shape.copy()
        p[9,1]+=.12*np.sin(fi/max(fps,1)*3+i)
        p*=h*.65
        p+=np.array([w*(.38+.24*i),h*.48])
        out.append(make_detection(p,np.ones(17)))
    return out

def synthetic_dropout_detections(frame,fi,fps):
    """Pose observations intentionally missing; no real model is used."""
    h,w=frame.shape[:2]
    samples=synthetic_detections(frame,fi,fps)
    from .tracker import make_detection
    base=samples[0].points
    out=[]
    for j in range(4):
        # Drop individual #2 for a short interval, then all for a short interval.
        sec=fi/fps
        if (.45<=sec<.8 and j==1) or (1.25<=sec<1.5):
            continue
        pts=(base-base.mean(axis=0))*.85+np.array([w*(.125+.25*j),h*.47])
        out.append(make_detection(pts,np.ones(17)))
    return out

def main():
    args=args_parser().parse_args()
    if args.smoke_dropouts:args.smoke=True
    import cv2
    from .tracker import Tracker
    from .individual import IndividualHistory
    from .telemetry import ResourceSampler,FIELDS as TELEMETRY_FIELDS
    from .focus import FocusSelector
    from .head import head_observation
    from .overlay import draw_hud
    cfg=json.loads(Path(args.config).read_text())
    for name in ("device","model","quality"):
        if getattr(args,name):
            cfg[name]=getattr(args,name)
    cfg.setdefault("max_subjects",4)
    cfg.setdefault("focus_grace_seconds",1.2)
    cfg.setdefault("lock_subjects",False)
    cfg.setdefault("show_head",True)
    for name in ("max_subjects","lock_subjects","show_head","focus_grace_seconds","max_missing_seconds"):
        if getattr(args,name) is not None:
            cfg[name]=getattr(args,name)
    if cfg["max_subjects"]<0 or any(not math.isfinite(cfg[k]) or cfg[k]<0 for k in ("focus_grace_seconds","max_missing_seconds")):
        raise SystemExit("Focus limit and retention durations must be finite and non-negative")
    if args.show_face_landmarks is not None:
        cfg["show_face_landmarks"]=args.show_face_landmarks
    if cfg["model"]!="wholebody":
        cfg["show_face_landmarks"]=False
    if args.hourly_cost is not None and (not math.isfinite(args.hourly_cost) or args.hourly_cost<0):
        raise SystemExit("--hourly-cost must be a finite non-negative amount")
    if args.max_seconds is not None and args.max_seconds<=0:
        raise SystemExit("--max-seconds must be positive")
    source=Path(args.input).expanduser().resolve()
    if not source.is_file():
        raise SystemExit(f"Input file not found: {source}")
    out=Path(args.output or f"outputs/run_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    if out.exists():
        raise SystemExit(f"Output already exists: {out}. Choose a new path.")
    # Hashing happens before timed inference and is kept local for provenance.
    sha256=hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            sha256.update(chunk)
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit("OpenCV cannot decode input video")
    fps=float(args.fps if args.fps is not None else cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps<=0:
        cap.release()
        raise SystemExit("Missing input FPS; provide --fps with its verified value")
    ok,frame=cap.read()
    if not ok:
        cap.release()
        raise SystemExit("Input contains no readable video frames")
    h,w=frame.shape[:2]
    if not args.smoke:
        from .backend import PoseBackend
        print(f"Loading model: {cfg['model']} [{cfg['quality']}] on {cfg['device']}")
        engine=PoseBackend(cfg["device"],cfg["model"],cfg["quality"],float(cfg["keypoint_threshold"]))
        print("Warming up on first frame (excluded from timing)")
        engine.infer(frame)
    else:
        engine=None
        print("SMOKE TEST ONLY: synthetic keypoints")
    tracker=Tracker(max_missing=max(1,round(fps*cfg["max_missing_seconds"])))
    focus=FocusSelector(cfg["max_subjects"],round(fps*cfg["focus_grace_seconds"]),cfg["lock_subjects"])
    individual=IndividualHistory(max(2,round(fps*cfg["history_seconds"])))
    # OpenCV may use odd canvas dimensions incorrectly; pad 1px, no scaling.
    ow,oh=w+(w%2),h+(h%2)
    out.mkdir(parents=True,exist_ok=False)
    intermediate=out/"annotated_mp4v.mp4"
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*"mp4v"),fps,(ow,oh))
    if not writer.isOpened():
        cap.release()
        raise SystemExit("Could not initialize MP4 video writer")
    limit=max(1,int(args.max_seconds*fps)) if args.max_seconds else None
    idx=0
    loop_times=[]
    inference_times=[]
    focus_counts=[]
    slot_assigned=[0]*len(focus.slots)
    slot_observed=[0]*len(focus.slots)
    detected_counts=[]
    observed_ids=set()
    sampler=ResourceSampler(interval=.5,gpu=cfg["device"]=="cuda" and not args.smoke).start()
    last_tick=time.perf_counter()
    wall_start=last_tick
    try:
        with (out/"tracks.csv").open("w",newline="") as tf,(out/"frames.csv").open("w",newline="") as ff,(out/"slots.csv").open("w",newline="") as sf:
            tc=csv.writer(tf)
            fc=csv.writer(ff)
            sc=csv.writer(sf)
            sc.writerow(["frame","video_seconds","slot","track_id","status"])
            tc.writerow(["frame","video_seconds","track_id","keypoint_mean_confidence","visible_body_keypoints","relative_pose_motion_per_s","visible_face_landmarks","head_x_px","head_y_px","head_roll_deg"])
            fc.writerow(["frame","video_seconds","active_tracks","detected_tracks_total","inference_ms","previous_processing_fps"])
            while ok and (limit is None or idx<limit):
                timestamp=idx/fps
                t0=time.perf_counter()
                detected=(synthetic_dropout_detections(frame,idx,fps) if args.smoke_dropouts else synthetic_detections(frame,idx,fps)) if args.smoke else engine.infer(frame)
                infer_ms=(time.perf_counter()-t0)*1000
                all_tracks=tracker.update(detected,idx,fps)
                active=focus.update(all_tracks,idx)
                observed_ids.update(t.id for t in active)
                active_ids={t.id for t in active}
                for j,id_ in enumerate(focus.slots):
                    assigned=id_ is not None
                    observed=assigned and id_ in active_ids
                    slot_assigned[j]+=int(assigned)
                    slot_observed[j]+=int(observed)
                    sc.writerow([idx,f"{timestamp:.4f}",j+1,id_ if assigned else "",
                                 "observed" if observed else ("missing" if assigned else "unassigned")])
                heads={t.id:head_observation(t,cfg["keypoint_threshold"]) for t in active} if cfg["show_head"] else {}
                individual.update(idx,active,heads,cfg["keypoint_threshold"])
                process_fps=float(1/np.mean(loop_times[-30:])) if loop_times else 0.0
                loop_cost=(time.perf_counter()-wall_start)*args.hourly_cost/3600 if args.hourly_cost is not None else None
                rendered=draw_hud(frame,active,individual,timestamp,fps,process_fps,infer_ms,
                                  "SMOKE" if args.smoke else cfg["model"],cfg["keypoint_threshold"],
                                  cfg["show_face_landmarks"],heads,len(all_tracks),cfg["max_subjects"],sampler.latest(),loop_cost,slot_ids=focus.slots)
                if ow!=w or oh!=h:
                    rendered=cv2.copyMakeBorder(rendered,0,oh-h,0,ow-w,cv2.BORDER_CONSTANT,value=(0,0,0))
                writer.write(rendered)
                for track in active:
                    d=track.detection
                    visible=int(np.sum(d.scores[:17]>=cfg["keypoint_threshold"]))
                    face=int(np.sum(d.scores[23:91]>=cfg["keypoint_threshold"])) if len(d.scores)>=91 else None
                    head=heads.get(track.id)
                    tc.writerow([idx,f"{timestamp:.4f}",track.id,f"{d.confidence:.4f}",visible,
                                 "" if track.motion is None else f"{track.motion:.5f}","" if face is None else face,
                                 "" if head is None else f"{head['x']:.2f}",
                                 "" if head is None else f"{head['y']:.2f}",
                                 "" if head is None or head["roll"] is None else f"{head['roll']:.2f}"])
                fc.writerow([idx,f"{timestamp:.4f}",len(active),len(all_tracks),f"{infer_ms:.3f}",f"{process_fps:.2f}"])
                inference_times.append(infer_ms)
                focus_counts.append(len(active))
                detected_counts.append(len(all_tracks))
                idx+=1
                if limit is not None and idx>=limit:
                    ok=False
                else:
                    ok,frame=cap.read()
                end=time.perf_counter()
                elapsed=max(end-last_tick,1e-9)
                loop_times.append(elapsed)
                last_tick=end
                if idx%max(1,round(fps*2))==0:
                    print(f"Frame {idx} | focus {len(active)}/{len(all_tracks)} | processing {idx/max(end-wall_start,1e-9):.1f} FPS",flush=True)
    finally:
        cap.release()
        writer.release()
        wall=max(time.perf_counter()-wall_start,1e-9)
        sampler.close()
    if idx==0:
        raise SystemExit("No frames processed")
    with (out/"telemetry.csv").open("w",newline="") as handle:
        writer_csv=csv.DictWriter(handle,fieldnames=TELEMETRY_FIELDS)
        writer_csv.writeheader()
        writer_csv.writerows(sampler.samples)
    with (out/"subjects.csv").open("w",newline="") as handle:
        writer_csv=csv.DictWriter(handle,fieldnames=["track_id","observed_frames","median_relative_pose_motion_per_s","median_visible_body_keypoints","median_visible_keypoint_confidence","median_2d_head_roll_deg","head_roll_available_frames"])
        writer_csv.writeheader()
        writer_csv.writerows(individual.rows())
    # No source audio copied; this intentionally limits personal data in outputs.
    final_video=out/"annotated.mp4"
    if not args.no_h264 and shutil.which("ffmpeg"):
        proc=subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(intermediate),
                             "-an","-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",
                             "-movflags","+faststart",str(final_video)])
        if proc.returncode==0 and final_video.is_file():
            intermediate.unlink()
        else:
            final_video.unlink(missing_ok=True)
            final_video=intermediate
    else:
        final_video=intermediate
    perf=idx/wall
    packages={}
    for pkg in ("rtmlib","onnxruntime","onnxruntime-gpu","numpy","scipy","opencv-contrib-python-headless","Pillow","psutil","nvidia-ml-py"):
        try: packages[pkg]=version(pkg)
        except PackageNotFoundError: pass
    summary={"version":__version__,"synthetic_smoke_test":args.smoke,"synthetic_dropouts":args.smoke_dropouts,"source_file":source.name,
             "source_sha256":sha256.hexdigest(),"python_version":platform.python_version(),"packages":packages,
             "source_resolution":[w,h],"source_fps":fps,"frames_processed":idx,
             "processed_video_seconds":idx/fps,"processing_wall_seconds":wall,
             "processing_fps":perf,"throughput_realtime_factor":perf/fps,
             "inference_ms_median":float(np.median(inference_times)),
             "inference_ms_p95":float(np.percentile(inference_times,95)),
             "unique_track_ids_assigned":tracker.next_id-1,
             "unique_focused_ids":len(observed_ids),
             "max_simultaneous_tracks":max(focus_counts,default=0),
             "max_detected_tracks":max(detected_counts,default=0),
             "slot_observation_coverage":[{"slot":j+1,"assigned_frames":a,"observed_frames":o,
                "observed_fraction_when_assigned":o/a if a else None} for j,(a,o) in enumerate(zip(slot_assigned,slot_observed))],
             "model_session_providers":engine.providers if engine else [],
             "config":cfg,"video":final_video.name,"hardware":sampler.summary(),
             "hourly_cost_usd":args.hourly_cost,"estimated_loop_cost_usd":wall*args.hourly_cost/3600 if args.hourly_cost is not None else None,
             "timing_scope":"First-frame model warmup and final H.264 conversion excluded; loop includes frame read, inference, tracking, overlay, CSV and MP4 write. Offline throughput is not live camera latency."}
    (out/"benchmark.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    print(f"Complete: {out}")
