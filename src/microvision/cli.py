import argparse
from contextlib import nullcontext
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
    p.add_argument("--mode",choices=["individual","classroom"],default="individual",help="Whole-class anonymous aggregate or existing four-slot pipeline")
    p.add_argument("--classroom-tiles",type=int,choices=[1,2,3],default=2,help="1 full frame, or full frame plus NxN overlapping tiles")
    p.add_argument("--classroom-pose-tiles",type=int,choices=[1,2,3],help="Override pose tile count independently")
    p.add_argument("--classroom-face-tiles",type=int,choices=[1,2,3],help="Override face tile count independently")
    p.add_argument("--classroom-pose-workers",type=int,choices=[1,2,3,4],default=1,help="Independent RTMO sessions for parallel tiles; experimental, extra VRAM")
    p.add_argument("--classroom-face-workers",type=int,choices=[1,2,3,4],default=1,help="Independent YuNet CPU instances for parallel tiles")
    p.add_argument("--classroom-async-render",action=argparse.BooleanOptionalAction,default=False,help="Overlap rendering/encoding the previous frame with current inference, no frame drops")
    p.add_argument("--classroom-enhance",choices=["none","contrast","denoise"],default="contrast",help="Detection-only luma preprocessing; never applied to motion or original display")
    p.add_argument("--classroom-dual-pass",action="store_true",help="Experimental original + enhanced detector union and duplicate suppression (costs extra inference)")
    p.add_argument("--classroom-upscale",type=int,choices=[1,2],default=2,help="Face detection crop upscale, no invented details")
    p.add_argument("--classroom-face-threshold",type=float,default=.60)
    p.add_argument("--classroom-landmarks",action="store_true",help="Aggregate valid original-frame Face6 landmark sets, not per-ID geometry")
    p.add_argument("--classroom-flow",choices=["dis","raft"],default="dis",help="DIS baseline or optional torchvision RAFT-Large")
    p.add_argument("--classroom-flow-size",type=int,choices=[480,640,960],default=640)
    p.add_argument("--classroom-motion-threshold",type=float,default=.30,help="Moving pixel threshold: percent image diagonal per second")
    p.add_argument("--classroom-heatmap-style",choices=["smooth","grid"],default="smooth",help="Soft interpolated visualization or legacy cell grid")
    p.add_argument("--classroom-heatmap-smooth-seconds",type=float,default=.75,help="Display EMA time constant in video seconds; 0 disables. CSV remains raw.")
    p.add_argument("--classroom-heatmap-opacity",type=float,default=.75,help="Maximum heatmap overlay alpha (0–1); raw measurements unchanged")
    p.add_argument("--classroom-heatmap-max",type=float,default=8.,help="Fixed color saturation in moving-pixel percent (raw CSV always 0–100)")
    p.add_argument("--classroom-debug-detections",action="store_true",help="Draw only current anonymous body skeletons and face boxes for visual validation")
    p.add_argument("--classroom-zone-cards",action=argparse.BooleanOptionalAction,default=True,help="Compact aggregate zone cards; hide for maximal scene area")
    p.add_argument("--classroom-grid",type=int,nargs=2,default=[4,3],metavar=("COLS","ROWS"))
    p.add_argument("--classroom-roi",type=float,nargs=4,default=[0,0,1,1],metavar=("X1","Y1","X2","Y2"),help="Normalized region to analyze, e.g. crop static watermark")
    p.add_argument("--classroom-parallel",action=argparse.BooleanOptionalAction,default=True,help="Concurrent independent pose, face and flow branches")
    p.add_argument("--input",required=True,help="Local MP4/MOV/AVI; do not commit student footage")
    p.add_argument("--output",default=None,help="New output directory (must not exist)")
    p.add_argument("--config",default=str(ROOT/"configs/default.json"))
    p.add_argument("--device",choices=["cpu","cuda"])
    p.add_argument("--pipeline",choices=["pose-first","person-first"],default=None,help="Choose pose-first or track person detector boxes before selected pose/face crops")
    p.add_argument("--model",choices=["rtmo","rtmpose","wholebody"])
    p.add_argument("--quality",choices=["lightweight","balanced","performance"])
    p.add_argument("--parallel-workers",type=int,default=None,help="1–4 concurrent selected-crop tasks; experimental CUDA submission")
    p.add_argument("--async-write",action=argparse.BooleanOptionalAction,default=None,help="Encode frames on a bounded background queue; never skip frames")
    p.add_argument("--opencv-threads",type=int,default=None,help="OpenCV internal threads (default 1 with parallel workers)")
    p.add_argument("--max-seconds",type=float,default=None,help="Limit clip length for affordable experiments")
    p.add_argument("--fps",type=float,default=None,help="Override source FPS only when necessary")
    p.add_argument("--max-subjects",type=int,default=None,help="Limit focused tracks; 0 = all tracks")
    p.add_argument("--person-tracker",choices=["cascade","legacy"],default=None,help="Person-first box association: confidence cascade (default) or v0.10 legacy for A/B")
    p.add_argument("--person-low-conf",type=float,default=None,help="Low detector score for recovery only, never starts an ID")
    p.add_argument("--person-conf",type=float,default=None,help="Strong YOLOX confidence for new tracks in person-first mode")
    p.add_argument("--focus-init-seconds",type=float,default=None,help="Initial person-first observation window before locking four slots")
    p.add_argument("--show-person-candidates",action=argparse.BooleanOptionalAction,default=None,help="Diagnostic overlay of unselected detector boxes and confidence")
    p.add_argument("--focus-grace-seconds",type=float,default=None,help="How long a missing ID reserves its display slot before replacement")
    p.add_argument("--max-missing-seconds",type=float,default=None,help="Geometric association lifetime during missed detection; longer can increase ID switches")
    p.add_argument("--stable",action=argparse.BooleanOptionalAction,default=None,help="Conservative temporal tracking profile: confirmed slots, motion/torso association and labeled short visual holds")
    p.add_argument("--visual-hold-seconds",type=float,default=None,help="Maximum age of explicitly labeled last-observation display (not measurements)")
    p.add_argument("--face-det-threshold",type=float,default=None,help="YuNet detector score threshold")
    p.add_argument("--lock-subjects",action=argparse.BooleanOptionalAction,default=None,help="Never replace focused IDs after they disappear")
    p.add_argument("--show-head",action=argparse.BooleanOptionalAction,default=None,help="Display observable head position and 2D eye-line roll")
    p.add_argument("--show-face-landmarks", action=argparse.BooleanOptionalAction, default=None, help="Draw visible facial points only with wholebody; never identifies faces")
    p.add_argument("--face",action=argparse.BooleanOptionalAction,default=None,help="Experimental per-slot face detector, landmarks and head orientation")
    p.add_argument("--facial-geometry",action=argparse.BooleanOptionalAction,default=None,help="Visible lip/brow geometry bars, not emotion recognition; requires --face")
    p.add_argument("--facial-activity","--expression",action=argparse.BooleanOptionalAction,default=None,help="Observable facial landmark deformation bar (not emotion classification); requires --face")
    p.add_argument("--face-quality",choices=["lightweight","balanced","performance"],default=None)
    p.add_argument("--min-face-px",type=float,default=None,help="Reject smaller source-image face boxes")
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
    if args.mode=="classroom":
        from .classroom import run
        return run(args,json.loads(Path(args.config).read_text()))
    import cv2
    from .tracker import Tracker,StableTracker
    from .individual import IndividualHistory
    from .telemetry import ResourceSampler,FIELDS as TELEMETRY_FIELDS
    from .focus import FocusSelector,ForegroundFocusSelector
    from .head import head_observation
    from .overlay import draw_hud
    cfg=json.loads(Path(args.config).read_text())
    for name in ("device","model","quality"):
        if getattr(args,name):
            cfg[name]=getattr(args,name)
    cfg.setdefault("pipeline","pose-first")
    if args.pipeline is not None:cfg["pipeline"]=args.pipeline
    person_first=cfg["pipeline"]=="person-first"
    if person_first:
        if args.model and args.model!="rtmpose":raise SystemExit("person-first requires --model rtmpose")
        cfg["model"]="rtmpose"
    cfg.setdefault("parallel_workers",1)
    cfg.setdefault("async_write",False)
    cfg.setdefault("opencv_threads",None)
    for name in ("parallel_workers","async_write","opencv_threads"):
        if getattr(args,name) is not None:cfg[name]=getattr(args,name)
    if not isinstance(cfg["parallel_workers"],int) or not 1<=cfg["parallel_workers"]<=4:
        raise SystemExit("--parallel-workers must be 1–4")
    if cfg["opencv_threads"] is None and cfg["parallel_workers"]>1:cfg["opencv_threads"]=1
    if cfg["opencv_threads"] is not None:
        if not isinstance(cfg["opencv_threads"],int) or not 1<=cfg["opencv_threads"]<=32:
            raise SystemExit("--opencv-threads must be 1–32")
        cv2.setNumThreads(cfg["opencv_threads"])
    print(f"Crop workers: {cfg['parallel_workers']} | OpenCV threads: {cv2.getNumThreads()} | async writer: {cfg['async_write']}")
    from .parallel import CropWorkers,OrderedVideoWriter
    workers=CropWorkers(cfg["parallel_workers"])
    cfg.setdefault("person_tracker","cascade")
    cfg.setdefault("person_conf",.40)
    cfg.setdefault("focus_init_seconds",1.0)
    cfg.setdefault("show_person_candidates",False)
    for name in ("person_tracker","person_conf","focus_init_seconds","show_person_candidates","person_low_conf"):
        if getattr(args,name) is not None:cfg[name]=getattr(args,name)
    if not math.isfinite(cfg["person_conf"]) or not .05<=cfg["person_conf"]<=.99:
        raise SystemExit("--person-conf must be between 0.05 and 0.99")
    cfg.setdefault("person_low_conf",min(.15,cfg["person_conf"]))
    if cfg["person_tracker"] not in ("cascade","legacy") or not math.isfinite(cfg["person_low_conf"]) or not .01<=cfg["person_low_conf"]<=cfg["person_conf"]:
        raise SystemExit("--person-low-conf must be between 0.01 and --person-conf")
    cascade=person_first and cfg["person_tracker"]=="cascade"
    detector_floor=cfg["person_low_conf"] if cascade else cfg["person_conf"]
    if not math.isfinite(cfg["focus_init_seconds"]) or not 0<=cfg["focus_init_seconds"]<=10:
        raise SystemExit("--focus-init-seconds must be between 0 and 10")
    cfg.setdefault("max_subjects",4)
    cfg.setdefault("focus_grace_seconds",1.2)
    cfg.setdefault("lock_subjects",False)
    cfg.setdefault("show_head",True)
    cfg.setdefault("face",False)
    cfg.setdefault("face_quality","performance")
    cfg.setdefault("facial_activity",False)
    cfg.setdefault("facial_geometry",False)
    cfg.setdefault("min_face_px",28.0)
    cfg.setdefault("face_threshold",.45)
    cfg.setdefault("stable",False)
    if person_first:cfg["stable"]=True
    if args.stable is not None:cfg["stable"]=args.stable
    cfg.setdefault("visual_hold_seconds",.25 if cfg["stable"] else 0.)
    cfg.setdefault("face_det_threshold",.70 if cfg["stable"] else .75)
    if cfg["stable"]:
        # Lock the first confirmed slots by default; explicit CLI overrides still win.
        cfg["lock_subjects"]=True
        cfg["max_missing_seconds"]=.8 if cascade else 1.6
        cfg["focus_grace_seconds"]=2.0
    for name in ("max_subjects","lock_subjects","show_head","focus_grace_seconds","max_missing_seconds","face","face_quality","min_face_px","visual_hold_seconds","face_det_threshold","facial_activity","facial_geometry"):
        if getattr(args,name) is not None:
            cfg[name]=getattr(args,name)
    if person_first and not 1<=cfg["max_subjects"]<=4:
        raise SystemExit("person-first requires 1–4 selected slots")
    if cfg["facial_geometry"] and not cfg["face"]:
        raise SystemExit("--facial-geometry requires --face")
    if cfg["facial_activity"] and not cfg["face"]:
        raise SystemExit("--facial-activity requires --face")
    if cfg["max_subjects"]<0 or any(not math.isfinite(cfg[k]) or cfg[k]<0 for k in ("focus_grace_seconds","max_missing_seconds")):
        raise SystemExit("Focus limit and retention durations must be finite and non-negative")
    if not math.isfinite(cfg["visual_hold_seconds"]) or not 0<=cfg["visual_hold_seconds"]<=.5:
        raise SystemExit("--visual-hold-seconds must be between 0 and 0.5")
    if not math.isfinite(cfg["face_det_threshold"]) or not .4<=cfg["face_det_threshold"]<=.99:
        raise SystemExit("--face-det-threshold must be between 0.4 and 0.99")
    if not math.isfinite(cfg["min_face_px"]) or cfg["min_face_px"]<10:
        raise SystemExit("--min-face-px must be finite and >=10")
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
    if person_first:
        from .person_first import PersonFirstBackend,PersonBoxTracker,ConfidenceCascadeTracker,PersonPoseAssembler,synthetic_people,synthetic_selected_poses
    if not args.smoke:
        from .backend import PoseBackend
        print(f"Loading model: {cfg['model']} [{cfg['quality']}] on {cfg['device']}")
        if person_first:
            engine=PersonFirstBackend(cfg["device"],cfg["quality"],float(cfg["keypoint_threshold"]),detector_floor,workers=workers)
            print("Person-first detector / pose preflight on blank pixels (excluded from timing)")
            engine.preflight(np.zeros_like(frame))
        else:
            engine=PoseBackend(cfg["device"],cfg["model"],cfg["quality"],float(cfg["keypoint_threshold"]))
            print("Warming up on first frame (excluded from timing)")
            engine.infer(frame)
    else:
        engine=None
        print("SMOKE TEST ONLY: synthetic keypoints")
    face_engine=None
    if cfg["face"]:
        from .face import FaceBackend,synthetic_faces
        if not args.smoke:
            face_engine=FaceBackend(cfg["device"],cfg["face_quality"],cfg["min_face_px"],cfg["face_threshold"],
                                    detector_threshold=cfg["face_det_threshold"],hint_frames=round(.25*fps) if cfg["stable"] else 0,workers=workers)
            print("Face landmark preflight with blank pixels (excluded from timing)")
            face_engine.preflight()
            print("Face model providers:",face_engine.providers)
    max_missing=max(1,round(fps*cfg["max_missing_seconds"]))
    tracker=(ConfidenceCascadeTracker(max_missing,cfg["person_conf"],cfg["person_low_conf"]) if cascade else PersonBoxTracker(max_missing=max_missing)) if person_first else (StableTracker(max_missing=max_missing,threshold=cfg["keypoint_threshold"]) if cfg["stable"] else Tracker(max_missing=max_missing))
    assembler=PersonPoseAssembler(cfg["keypoint_threshold"]) if person_first else None
    focus=FocusSelector(cfg["max_subjects"],round(fps*cfg["focus_grace_seconds"]),cfg["lock_subjects"],min_hits=3 if cfg["stable"] else 1)
    if person_first:
        focus=ForegroundFocusSelector(cfg["max_subjects"],round(fps*cfg["focus_grace_seconds"]),cfg["lock_subjects"],
            min_hits=3 if cfg["stable"] else 1,warmup_frames=max(3 if cfg["stable"] else 1,round(cfg["focus_init_seconds"]*fps)),recent_frames=min(max_missing,max(1,round(.35*fps))),min_confidence=cfg["person_conf"] if cascade else 0.)
    visual=None
    if cfg["stable"] or cfg["visual_hold_seconds"]>0:
        from .continuity import VisualContinuity
        visual=VisualContinuity(cfg["keypoint_threshold"],int(fps*cfg["visual_hold_seconds"]))
    individual=IndividualHistory(max(2,round(fps*cfg["history_seconds"])))
    activity=None
    if cfg["facial_activity"]:
        from .facial_activity import FacialActivity,BAR_MAX_PCT
        activity=FacialActivity(fps)
    geometry=None
    if cfg["facial_geometry"]:
        from .facial_geometry import FacialGeometry,METRICS
        geometry=FacialGeometry(fps)
    slot_geometry=[{k:0 for k in ("lip_lift","mouth_gap","brow_up_delta","brow_in_delta")} for _ in focus.slots]
    slot_activity=[0]*len(focus.slots)
    # OpenCV may use odd canvas dimensions incorrectly; pad 1px, no scaling.
    ow,oh=w+(w%2),h+(h%2)
    out.mkdir(parents=True,exist_ok=False)
    intermediate=out/"annotated_mp4v.mp4"
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*"mp4v"),fps,(ow,oh))
    if not writer.isOpened():
        cap.release()
        raise SystemExit("Could not initialize MP4 video writer")
    if cfg["async_write"]:writer=OrderedVideoWriter(writer,depth=4)
    limit=max(1,int(args.max_seconds*fps)) if args.max_seconds else None
    idx=0
    loop_times=[]
    inference_times=[]
    face_times=[]
    stage_profiles=[]
    person_detector_times=[]
    selected_pose_times=[]
    selected_person_counts=[]
    face_counts=[]
    focus_counts=[]
    slot_assigned=[0]*len(focus.slots)
    slot_observed=[0]*len(focus.slots)
    slot_faces=[0]*len(focus.slots)
    slot_faces_with_pose=[0]*len(focus.slots)
    slot_person_observed=[0]*len(focus.slots)
    slot_body_holds=[0]*len(focus.slots)
    slot_face_holds=[0]*len(focus.slots)
    ambiguous_total=0
    slot_uncertain=[0]*len(focus.slots)
    slot_weak=[0]*len(focus.slots)
    detected_counts=[]
    observed_ids=set()
    sampler=ResourceSampler(interval=.5,gpu=cfg["device"]=="cuda" and not args.smoke).start()
    last_tick=time.perf_counter()
    wall_start=last_tick
    try:
        with (out/"tracks.csv").open("w",newline="") as tf,(out/"frames.csv").open("w",newline="") as ff,(out/"slots.csv").open("w",newline="") as sf, ((out/"persons.csv").open("w",newline="") if person_first else nullcontext()) as pf, ((out/"facial_geometry.csv").open("w",newline="") if geometry else nullcontext()) as gf:
            gc=csv.writer(gf) if geometry else None
            if gc:gc.writerow(["frame","video_seconds","slot","track_id",*(m+"_pct_eye_distance" for m in METRICS),"geometry_status","visible_geometry_flags"])
            tc=csv.writer(tf)
            fc=csv.writer(ff)
            sc=csv.writer(sf)
            pc=csv.writer(pf) if person_first else None
            if pc:pc.writerow(["frame","video_seconds","track_id","selected_slot","confidence","x1","y1","x2","y2","area_px2","focus_score","association_status"])
            sc.writerow(["frame","video_seconds","slot","track_id","status","face_status","body_visual_hold","face_visual_hold","facial_change_pct_width","facial_change_status","person_status"])
            tc.writerow(["frame","video_seconds","track_id","keypoint_mean_confidence","visible_body_keypoints","relative_pose_motion_per_s","visible_face_landmarks","head_x_px","head_y_px","head_roll_deg","face_detector_score","face_landmark_count","face_yaw_est_deg","face_pitch_est_deg","face_roll_2d_deg","facial_change_pct_width","facial_change_status","person_status","pose_status"])
            fc.writerow(["frame","video_seconds","active_tracks","detected_tracks_total","inference_ms","previous_processing_fps","face_stage_ms","face_observations","person_detector_ms","selected_pose_stage_ms","selected_person_tracks"])
            while ok and (limit is None or idx<limit):
                timestamp=idx/fps
                t0=time.perf_counter()
                det_ms=None;pose_ms=None;person_active=None;person_candidates=None
                face_detection_ms=None;face_landmark_ms=None
                if person_first:
                    fake=synthetic_people(frame,idx,fps,args.smoke_dropouts) if args.smoke else None
                    detected=[d for d,_ in fake if d.confidence>=detector_floor] if args.smoke else engine.detect(frame)
                    det_ms=(time.perf_counter()-t0)*1000
                    all_tracks=tracker.update(detected,idx,fps)
                    person_active=focus.update(all_tracks,idx)
                    from .tracker import area
                    matched={id(t.detection):t.id for t in all_tracks}
                    slots_by_id={id_:j+1 for j,id_ in enumerate(focus.slots) if id_ is not None}
                    person_candidates=[]
                    for d in detected:
                        id_=matched.get(id(d));slot=slots_by_id.get(id_)
                        pc.writerow([idx,f"{timestamp:.4f}","" if id_ is None else id_,"" if slot is None else slot,
                            f"{d.confidence:.4f}",*(f"{v:.2f}" for v in d.box),f"{area(d.box):.2f}",
                            "" if id_ not in focus.scores else f"{focus.scores[id_]:.2f}",tracker.status.get(id(d),"unmatched") if cascade else ("unmatched" if id_ is None else "matched")])
                        if slot is None:person_candidates.append((d,id_))
                    p0=time.perf_counter()
                    tracking_ms=(p0-t0)*1000-det_ms
                    pred=synthetic_selected_poses(person_active,fake) if args.smoke else engine.pose(frame,person_active)
                    pose_ms=(time.perf_counter()-p0)*1000
                    active,analysis_tracks=assembler.assemble(idx,fps,person_active,pred)
                    infer_ms=det_ms+pose_ms
                    person_detector_times.append(det_ms);selected_pose_times.append(pose_ms)
                    selected_person_counts.append(len(person_active))
                    observed_ids.update(t.id for t in person_active)
                else:
                    detected=(synthetic_dropout_detections(frame,idx,fps) if args.smoke_dropouts else synthetic_detections(frame,idx,fps)) if args.smoke else engine.infer(frame)
                    infer_ms=(time.perf_counter()-t0)*1000
                    all_tracks=tracker.update(detected,idx,fps)
                    active=focus.update(all_tracks,idx)
                    analysis_tracks=active
                    observed_ids.update(t.id for t in active)
                    tracking_ms=(time.perf_counter()-t0)*1000-infer_ms
                ambiguous_total+=getattr(tracker,"ambiguous_detections",0)
                uncertain=getattr(tracker,"uncertain_ids",set())
                if visual and uncertain:
                    visual.invalidate(uncertain)  # do not hold a possibly wrong subject through a crossing
                faces={}
                face_stage_ms=None
                if cfg["face"]:
                    visible_slots=set(focus.slots[:4])
                    selected_for_face=[t for t in analysis_tracks if t.id in visible_slots]
                    tf0=time.perf_counter()
                    faces=synthetic_faces(frame,selected_for_face,idx,person_first=person_first,structured_geometry=geometry is not None) if args.smoke else face_engine.infer(frame,selected_for_face,cfg["keypoint_threshold"],frame_index=idx,person_first=person_first)
                    face_stage_ms=(time.perf_counter()-tf0)*1000
                    if not args.smoke:
                        face_detection_ms=face_engine.last_detection_ms
                        face_landmark_ms=face_engine.last_landmark_ms
                    face_times.append(face_stage_ms)
                    face_counts.append(len(faces))
                analysis_start=time.perf_counter()
                if activity:activity.update(idx,faces,focus.slots[:4])
                if geometry:geometry.update(idx,faces,focus.slots[:4])
                changes=activity.values if activity else {}
                change_reasons=activity.reasons if activity else {}
                render_tracks,render_faces=visual.update(idx,active,faces,focus.slots) if visual else (active,faces)
                active_ids={t.id for t in active}
                person_ids={t.id for t in person_active} if person_first else active_ids
                weak_ids={t.id for t in person_active if tracker.status.get(id(t.detection))=="weak_match"} if cascade else set()
                for j,id_ in enumerate(focus.slots):
                    assigned=id_ is not None
                    observed=assigned and id_ in active_ids
                    slot_assigned[j]+=int(assigned)
                    slot_observed[j]+=int(observed)
                    person_observed=id_ in person_ids
                    slot_person_observed[j]+=int(person_observed)
                    slot_uncertain[j]+=int(id_ in uncertain)
                    slot_weak[j]+=int(id_ in weak_ids)
                    face=faces.get(id_)
                    slot_faces[j]+=int(face is not None)
                    slot_faces_with_pose[j]+=int(face is not None and observed)
                    body_hold=visual is not None and id_ in visual.body_hold
                    face_hold=visual is not None and id_ in visual.face_hold
                    slot_body_holds[j]+=int(body_hold)
                    slot_face_holds[j]+=int(face_hold)
                    value=changes.get(id_)
                    slot_activity[j]+=int(value is not None)
                    if geometry and j<4:
                        gv=geometry.values.get(id_,{})
                        for k in gv:slot_geometry[j][k]+=1
                        gc.writerow([idx,f"{timestamp:.4f}",j+1,id_ if assigned else "",*(f"{gv[k]:.4f}" if k in gv else "" for k in METRICS),geometry.reasons.get(id_,"UNASSIGNED"),";".join(geometry.signals.get(id_,[]))])
                    sc.writerow([idx,f"{timestamp:.4f}",j+1,id_ if assigned else "",
                                 "observed" if observed else ("missing" if assigned else "unassigned"),
                                 ("detected" if face is not None else ("missing" if person_observed else ("no_person" if person_first else "no_pose"))) if cfg["face"] and j<4 else "disabled",int(body_hold),int(face_hold),"" if value is None else f"{value:.4f}",change_reasons.get(id_,"unassigned" if id_ is None else "disabled"),("weak_match" if id_ in weak_ids else ("observed" if person_observed else ("ambiguous" if id_ in uncertain else ("missing" if assigned else "unassigned")))) if person_first else "not_used"])
                heads={t.id:head_observation(t,cfg["keypoint_threshold"]) for t in active} if cfg["show_head"] else {}
                # In face mode suppress the old body eye-line fallback, so no weak
                # body-based head values are silently substituted during face loss.
                if cfg["face"]:
                    heads={id_:{"x":(f.box[0]+f.box[2])/2,"y":(f.box[1]+f.box[3])/2,"roll":f.roll}
                           for id_,f in faces.items()} if cfg["show_head"] else {}
                individual.update(idx,active,heads,cfg["keypoint_threshold"])
                process_fps=float(1/np.mean(loop_times[-30:])) if loop_times else 0.0
                overlay_start=time.perf_counter()
                analysis_ms=(overlay_start-analysis_start)*1000
                rendered=draw_hud(frame,active,individual,timestamp,fps,process_fps,infer_ms,
                                  "SMOKE" if args.smoke else cfg["model"],cfg["keypoint_threshold"],
                                  cfg["show_face_landmarks"],heads,len(detected),cfg["max_subjects"],sampler.latest(),slot_ids=focus.slots,faces=faces,face_mode=cfg["face"],face_ms=face_stage_ms,quality=cfg["quality"],render_tracks=render_tracks,render_faces=render_faces,visual=visual,activity=activity,geometry=geometry,person_tracks=person_active,person_detect_ms=det_ms,selected_pose_ms=pose_ms,person_candidates=person_candidates if cfg["show_person_candidates"] else None,focus_initializing=person_first and focus.initializing)
                if ow!=w or oh!=h:
                    rendered=cv2.copyMakeBorder(rendered,0,oh-h,0,ow-w,cv2.BORDER_CONSTANT,value=(0,0,0))
                writer_start=time.perf_counter()
                overlay_ms=(writer_start-overlay_start)*1000
                writer.write(rendered)
                tail_start=time.perf_counter()
                writer_submit_ms=(tail_start-writer_start)*1000
                for track in analysis_tracks:
                    pose_observed=track.id in active_ids
                    d=track.detection
                    visible=int(np.sum(d.scores[:17]>=cfg["keypoint_threshold"]))
                    face=int(np.sum(d.scores[23:91]>=cfg["keypoint_threshold"])) if len(d.scores)>=91 else None
                    head=heads.get(track.id)
                    face_obs=faces.get(track.id)
                    tc.writerow([idx,f"{timestamp:.4f}",track.id,f"{d.confidence:.4f}" if pose_observed else "",visible if pose_observed else "",
                                 "" if track.motion is None else f"{track.motion:.5f}","" if face is None else face,
                                 "" if head is None else f"{head['x']:.2f}",
                                 "" if head is None else f"{head['y']:.2f}",
                                 "" if head is None or head["roll"] is None else f"{head['roll']:.2f}",
                                 "" if face_obs is None else round(face_obs.detection_score,4),
                                 "" if face_obs is None else face_obs.count,
                                 "" if face_obs is None or face_obs.yaw is None else round(face_obs.yaw,2),
                                 "" if face_obs is None or face_obs.pitch is None else round(face_obs.pitch,2),
                                 "" if face_obs is None or face_obs.roll is None else round(face_obs.roll,2),
                                 "" if track.id not in changes else f"{changes[track.id]:.4f}",
                                 change_reasons.get(track.id,"disabled"),"observed" if person_first else "not_used","observed" if pose_observed else "missing"])
                fc.writerow([idx,f"{timestamp:.4f}",len(active),len(detected),f"{infer_ms:.3f}",f"{process_fps:.2f}","" if face_stage_ms is None else f"{face_stage_ms:.3f}",len(faces),"" if det_ms is None else f"{det_ms:.3f}","" if pose_ms is None else f"{pose_ms:.3f}",len(person_active) if person_first else ""])
                inference_times.append(infer_ms)
                focus_counts.append(len(active))
                detected_counts.append(len(detected))
                read_start=time.perf_counter()
                csv_tail_ms=(read_start-tail_start)*1000
                idx+=1
                if limit is not None and idx>=limit:
                    ok=False
                else:
                    ok,frame=cap.read()
                end=time.perf_counter()
                elapsed=max(end-last_tick,1e-9)
                loop_times.append(elapsed)
                stage_profiles.append(dict(frame=idx-1,person_detector_ms=det_ms,selected_pose_ms=pose_ms,
                    body_backend_ms=infer_ms,tracking_ms=tracking_ms,face_stage_ms=face_stage_ms,
                    face_detection_ms=face_detection_ms,face_landmark_ms=face_landmark_ms,analysis_ms=analysis_ms,
                    overlay_ms=overlay_ms,writer_submit_ms=writer_submit_ms,csv_tail_ms=csv_tail_ms,
                    decode_next_ms=(end-read_start)*1000,loop_ms=elapsed*1000))
                last_tick=end
                if idx%max(1,round(fps*2))==0:
                    print(f"Frame {idx} | focus {len(active)}/{len(all_tracks)} | processing {idx/max(end-wall_start,1e-9):.1f} FPS",flush=True)
    finally:
        cap.release()
        try:
            writer.release()  # async queue must fully drain before throughput is reported
        finally:
            wall=max(time.perf_counter()-wall_start,1e-9)
            workers.close()
            sampler.close()
    if idx==0:
        raise SystemExit("No frames processed")
    if cfg["async_write"] and len(writer.encode_ms)!=idx:
        raise RuntimeError(f"Expected {idx} encoded frames; writer completed {len(writer.encode_ms)}")
    with (out/"profile.csv").open("w",newline="") as handle:
        profile_writer=csv.DictWriter(handle,fieldnames=list(stage_profiles[0]))
        profile_writer.writeheader();profile_writer.writerows(stage_profiles)
    def stage_stats(values):
        return {"median_ms":float(np.median(values)),"p95_ms":float(np.percentile(values,95))} if len(values) else None
    stages={key:stage_stats([row[key] for row in stage_profiles if row[key] is not None]) for key in stage_profiles[0] if key!="frame"}
    stages["writer_encode_ms"]=stage_stats(writer.encode_ms) if cfg["async_write"] else stages["writer_submit_ms"]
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
             "processing_fps":perf,"stage_profile":stages,
             "profiling_note":"Stage wall times; body_backend includes detector and selected pose, face_stage includes sub-stages; do not sum nested stages. Async writer submission includes backpressure, actual encoding is separate. Loop throughput includes final queue drain.","throughput_realtime_factor":perf/fps,
             "inference_ms_median":float(np.median(inference_times)),
             "inference_ms_p95":float(np.percentile(inference_times,95)),
             "person_detection_ms_median":float(np.median(person_detector_times)) if person_detector_times else None,
             "selected_pose_stage_ms_median":float(np.median(selected_pose_times)) if selected_pose_times else None,
             "max_selected_person_tracks":max(selected_person_counts,default=0) if person_first else None,
             "person_observation_coverage":[{"slot":j+1,"assigned_frames":a,"person_observed_frames":o,
                 "person_observed_fraction_when_assigned":o/a if a else None}
                 for j,(a,o) in enumerate(zip(slot_assigned,slot_person_observed))] if person_first else [],
             "face_observation_when_person_observed":[{"slot":j+1,"person_observed_frames":slot_person_observed[j],"face_detected_frames":n,
                 "face_detected_fraction":n/slot_person_observed[j] if slot_person_observed[j] else None} for j,n in enumerate(slot_faces[:4])] if person_first and cfg["face"] else [],
             "face_stage_ms_median":float(np.median(face_times)) if face_times else None,
             "face_stage_ms_p95":float(np.percentile(face_times,95)) if face_times else None,
             "facial_change":{"description":"Visible landmark deformation as percent face-box width; not emotion, attention or engagement",
                "window_s":activity.window_s,"bar_max_pct_width":BAR_MAX_PCT,
                "available_frames_by_slot":slot_activity[:4]} if activity else None,
             "facial_geometry":{"description":"Visible landmark geometry as % observed inter-eye distance; brow changes relative to first valid temporary reference; not FACS coding or emotion recognition",
                "reference_seconds":geometry.reference_s,"available_frames_by_slot":slot_geometry[:4]} if geometry else None,
             "face_model":{"providers":face_engine.providers,"url":face_engine.url,"detector_sha256":face_engine.detector_sha256} if face_engine else None,
             "face_observation_coverage":[{"slot":j+1,"pose_observed_frames":slot_observed[j],"face_detected_frames":n,
                 "face_detected_fraction_when_pose_observed":n/slot_observed[j] if slot_observed[j] else None}
                  for j,n in enumerate(slot_faces_with_pose[:4])] if cfg["face"] else [],
             "person_focus_ranking":"median(area_px2 * sqrt(detector_confidence)) * (0.7 + 0.3 * observation_fraction)" if person_first else None,
             "person_focus_initial_frames":focus.warmup if person_first else None,
             "tracking_basis":"person_detector_box" if person_first else "pose_landmarks",
             "person_tracker_events":tracker.totals if cascade else None,
             "association_by_slot":[{"slot":j+1,"weak_match_frames":w,"ambiguous_frames":a} for j,(w,a) in enumerate(zip(slot_weak,slot_uncertain))] if cascade else [],
             "association_note":"Association counters are diagnostics, not ground-truth ID-switch or accuracy metrics." if cascade else None,
             "unique_track_ids_assigned":tracker.next_id-1,
             "ambiguous_detection_observations":ambiguous_total,
             "visual_hold_frames_by_slot":[{"slot":j+1,"body_hold_frames":a,"face_hold_frames":b} for j,(a,b) in enumerate(zip(slot_body_holds,slot_face_holds))],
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
