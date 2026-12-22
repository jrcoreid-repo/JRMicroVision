"""Whole-scene observation, without persistent IDs or affect inference.

Independent full-frame/tiled body and face observations; motion from ORIGINAL
pixels. Export only frame-level counts and coarse spatial motion statistics.
"""
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import csv,hashlib,json,math,shutil,subprocess,time
import cv2
import numpy as np
from . import __version__
from .tracker import Detection,iou
from .face import YUNET_PATH,box_iou,clip_box

@dataclass
class FaceBox:
    box: tuple
    score: float

def tiles(w,h,n,overlap=.20):
    """Full-frame pass followed by overlapping native-resolution tiles."""
    yield (0,0,w,h)
    if n<=1:return
    tw=min(w,math.ceil(w/n*(1+overlap)));th=min(h,math.ceil(h/n*(1+overlap)))
    for y in np.linspace(0,h-th,n).round().astype(int):
        for x in np.linspace(0,w-tw,n).round().astype(int):
            yield (int(x),int(y),int(x+tw),int(y+th))

def enhance(frame,mode):
    if mode=="none":return frame
    # Luma-only enhancement without generative face restoration.
    ycc=cv2.cvtColor(frame,cv2.COLOR_BGR2YCrCb)
    y=ycc[:,:,0]
    if mode=="denoise":y=cv2.bilateralFilter(y,5,20,20)
    ycc[:,:,0]=cv2.createCLAHE(clipLimit=1.7,tileGridSize=(8,8)).apply(y)
    return cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)

def duplicate_pose(a,b,threshold):
    # Box overlap alone can merge neighboring, partially occluded people.
    p,q=a.points[:17],b.points[:17]
    valid=(a.scores[:17]>=threshold)&(b.scores[:17]>=threshold)&np.isfinite(p).all(1)&np.isfinite(q).all(1)
    if valid.sum()<4:return False
    scale=max(20.,min(a.box[3]-a.box[1],b.box[3]-b.box[1]))
    if iou(a.box,b.box)<.20:return False
    return float(np.median(np.linalg.norm(p[valid]-q[valid],axis=1)))/scale<.075

def merge_poses(candidates,threshold):
    ordered=sorted(candidates,key=lambda d:(-int(np.sum(d.scores[:17]>=threshold)),-d.confidence))
    kept=[]
    for d in ordered:
        if not any(duplicate_pose(d,k,threshold) for k in kept):kept.append(d)
    return kept

def merge_faces(candidates):
    kept=[]
    for d in sorted(candidates,key=lambda d:-d.score):
        if not any(box_iou(d.box,k.box)>.35 for k in kept):kept.append(d)
    return kept

def pose_observations(engine,frame,regions,threshold):
    out=[]
    for x1,y1,x2,y2 in regions:
        for d in engine.infer(frame[y1:y2,x1:x2]):
            offset=np.array([x1,y1])
            p=d.points+offset;b=d.box+np.tile(offset,2)
            box=clip_box(b,frame.shape[1],frame.shape[0])
            if box is not None:
                out.append(Detection(p,d.scores,np.asarray(box,float),d.confidence))
    return merge_poses(out,threshold)

class SceneFaceDetector:
    """Independent YuNet scan; no person ROI, face matching or tracking."""
    def __init__(self,path=YUNET_PATH,threshold=.60,min_px=16,max_side=1280,upscale=1):
        if not Path(path).is_file():raise FileNotFoundError("YuNet missing; run python scripts/setup_face.py")
        self.det=cv2.FaceDetectorYN.create(str(path),"",(320,320),threshold,.3,5000)
        self.min_px=min_px;self.max_side=max_side;self.upscale=upscale
    def infer(self,frame,regions):
        out=[];h,w=frame.shape[:2]
        for x1,y1,x2,y2 in regions:
            crop=frame[y1:y2,x1:x2];hh,ww=crop.shape[:2]
            factor=min(self.upscale,self.max_side/max(hh,ww))
            nw,nh=max(16,round(ww*factor)),max(16,round(hh*factor))
            data=cv2.resize(crop,(nw,nh),interpolation=cv2.INTER_CUBIC if factor>1 else cv2.INTER_AREA) if (nw,nh)!=(ww,hh) else crop
            self.det.setInputSize((nw,nh))
            _,rows=self.det.detect(data)
            if rows is None:continue
            sx,sy=ww/nw,hh/nh
            for row in rows:
                if len(row)<15 or not np.isfinite(row[:15]).all():continue
                x,y,bw,bh=row[:4]
                if min(bw*sx,bh*sy)<self.min_px:continue
                b=clip_box((x1+x*sx,y1+y*sy,x1+(x+bw)*sx,y1+(y+bh)*sy),w,h)
                if b is not None and min(b[2]-b[0],b[3]-b[1])>=self.min_px:out.append(FaceBox(b,float(row[14])))
        return merge_faces(out)

class FlowBackend:
    """DIS CPU or optional torchvision RAFT-Large. Always original frames."""
    def __init__(self,kind,device,max_side):
        self.kind=kind;self.max_side=max_side;self.previous=None
        if kind=="dis":
            self.model=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        else:
            try:
                import torch
                from torchvision.models.optical_flow import raft_large,Raft_Large_Weights
            except Exception as e:raise RuntimeError("RAFT requires compatible torch + torchvision; use --classroom-flow dis if unavailable") from e
            if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("RAFT CUDA unavailable")
            self.torch=torch;self.device=device;weights=Raft_Large_Weights.DEFAULT
            self.transform=weights.transforms();self.model=raft_large(weights=weights,progress=True).eval().to(device)
    def update(self,frame):
        h,w=frame.shape[:2];scale=min(1.,self.max_side/max(w,h))
        # RAFT correlation pyramid needs a minimum 128 pixels on each axis.
        nw=max(128,round(w*scale/8)*8) if self.kind=="raft" else max(16,round(w*scale))
        nh=max(128,round(h*scale/8)*8) if self.kind=="raft" else max(16,round(h*scale))
        src=cv2.resize(frame,(nw,nh),interpolation=cv2.INTER_AREA)
        curr=cv2.cvtColor(src,cv2.COLOR_BGR2GRAY if self.kind=="dis" else cv2.COLOR_BGR2RGB)
        if self.previous is None:
            self.previous=curr;return None
        if self.kind=="dis":flow=self.model.calc(self.previous,curr,None)
        else:
            torch=self.torch
            with torch.inference_mode():
                a=torch.from_numpy(self.previous.copy()).permute(2,0,1).unsqueeze(0)
                b=torch.from_numpy(curr.copy()).permute(2,0,1).unsqueeze(0)
                a,b=self.transform(a,b)
                flow=self.model(a.to(self.device),b.to(self.device))[-1][0].permute(1,2,0).cpu().numpy()
        # Dense flow can propagate through textureless/static regions. Gate it
        # with observed local temporal change (luma delta, after median shift)
        # so a single moving object does not color the entire class.
        old_gray=self.previous if self.kind=="dis" else cv2.cvtColor(self.previous,cv2.COLOR_RGB2GRAY)
        new_gray=curr if self.kind=="dis" else cv2.cvtColor(curr,cv2.COLOR_RGB2GRAY)
        delta=new_gray.astype(np.float32)-old_gray.astype(np.float32)
        delta-=np.median(delta)
        changed=cv2.dilate((np.abs(delta)>=6).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
        self.previous=curr
        # Remove only overall translational camera jitter; fixed camera assumed.
        flow=flow.astype(np.float32,copy=True)
        flow-=np.nanmedian(flow,axis=(0,1))
        flow[:,:,0]*=w/nw;flow[:,:,1]*=h/nh
        flow[~changed]=0
        return flow

def zone_motion(flow,shape,fps,grid,roi,threshold):
    """Fraction of ROI pixels moving above threshold (% diagonal/s).
    Missing is represented by None, not zero. Grid is image-space, not seats.
    """
    cols,rows=grid
    if flow is None:return [None]*(cols*rows),None
    h,w=shape[:2];fh,fw=flow.shape[:2]
    x1,y1,x2,y2=roi
    magnitude=np.linalg.norm(flow,axis=2)*fps*100/math.hypot(w,h)
    xs=np.round(np.linspace(x1*fw,x2*fw,cols+1)).astype(int)
    ys=np.round(np.linspace(y1*fh,y2*fh,rows+1)).astype(int)
    out=[];count=0;total=0
    for r in range(rows):
        for c in range(cols):
            arr=magnitude[ys[r]:ys[r+1],xs[c]:xs[c+1]]
            valid=np.isfinite(arr)
            n=int(valid.sum());m=int(np.sum(arr[valid]>=threshold))
            out.append(100*m/n if n else None)
            count+=m;total+=n
    return out,100*count/total if total else None

def render(frame,counts,zones,grid,roi,history,stats,timestamp,smoke=False,poses=None,face_boxes=None,threshold=.35,heatmax=20.):
    """Class-level only: coarse motion heatmap, aggregate counts and timeline."""
    from PIL import Image,ImageDraw
    from .overlay import panel,fit_text,txt,WHITE,DIM
    h,w=frame.shape[:2];s=max(.25,min(2.,w/1280,h/420));P=lambda n:max(1,round(n*s));F=lambda n:max(8,round(n*s))
    out=frame.copy();cols,rows=grid;x1,y1,x2,y2=roi
    xs=np.round(np.linspace(x1*w,x2*w,cols+1)).astype(int);ys=np.round(np.linspace(y1*h,y2*h,rows+1)).astype(int)
    # Fixed display scale, no adaptive contrast that makes static areas look active.
    palette=cv2.applyColorMap(np.arange(256,dtype=np.uint8).reshape(-1,1),cv2.COLORMAP_TURBO).reshape(-1,3)
    for r in range(rows):
        for c in range(cols):
            value=zones[r*cols+c]
            a,b=xs[c],xs[c+1];u,v=ys[r],ys[r+1]
            if b<=a or v<=u:continue
            if value is not None:
                color=palette[int(np.clip(value/heatmax,0,1)*255)]
                tile=out[u:v,a:b];blend=np.empty_like(tile);blend[:]=color
                alpha=.05+.30*math.sqrt(min(1,max(0,value)/heatmax))
                cv2.addWeighted(tile,1-alpha,blend,alpha,0,dst=tile)
            cv2.rectangle(out,(a,u),(b-1,v-1),(160,155,145),1)
    # Optional debugging overlay of current, unlabeled detections only.
    from .overlay import draw_skeleton,corner_box
    from types import SimpleNamespace
    for pose in poses or []:
        draw_skeleton(out,SimpleNamespace(detection=pose),threshold,s,False,None,(90,225,199))
    for face in face_boxes or []:corner_box(out,face.box,(255,185,100),s,.20)
    hud=Image.new("RGBA",(w,h),(0,0,0,0));d=ImageDraw.Draw(hud)
    pad=P(10);top=P(50);bottom=P(102);y=h-pad-bottom
    panel(d,(pad,pad,w-pad,pad+top),P(8),(12,21,31,238))
    fit_text(d,pad+P(10),pad+P(7),"MICROVISION · CLASSROOM",F(16),w*.31,WHITE,True)
    fit_text(d,pad+P(10),pad+P(29),f"v{__version__}  ·  {timestamp:.1f}s"+("  ·  SYNTHETIC" if smoke else ""),F(10),w*.31,DIM)
    fields=[("PROCESS / SOURCE FPS",stats["fps"]),("POSE",stats["pose"]),("FACE",stats["face"]),("FLOW",stats["flow"]),("GPU / VRAM",stats["gpu"]),("RAM",stats["ram"])]
    start=pad+w*.33;span=(w-pad-start)/len(fields)
    for k,(label,value) in enumerate(fields):
        x=start+k*span
        fit_text(d,x,pad+P(7),label,F(10),span-P(4),DIM,True)
        fit_text(d,x,pad+P(25),value,F(14),span-P(4),WHITE,True)
    panel(d,(pad,y,w-pad,h-pad),P(10),(12,21,31,235))
    metrics=[("Body poses",counts[0]),("Face boxes",counts[1]),("Valid landmark sets",counts[2]),("Moving ROI pixels",None if counts[3] is None else f"{counts[3]:.1f}%")]
    cw=(w-2*pad)*.56/4
    for i,(label,value) in enumerate(metrics):
        x=pad+P(10)+i*cw
        fit_text(d,x,y+P(12),label,F(11),cw-P(9),DIM)
        fit_text(d,x,y+P(32),"N/A" if value is None else str(value),F(23),cw-P(9),(100,222,204),True)
    x=pad+(w-2*pad)*.60;right=w-pad-P(10)
    fit_text(d,x,y+P(9),"SCENE MOTION · % ROI",F(10),right-x,DIM,True)
    gl,gt,gr,gb=x,y+P(27),right,y+P(70)
    for f in (0,.5,1):d.line((gl,gt+(gb-gt)*f,gr,gt+(gb-gt)*f),fill=(91,110,126,100),width=1)
    prev=None
    for i,value in enumerate(history):
        if value is None:prev=None;continue
        point=(gl+(gr-gl)*i/max(1,len(history)-1),gb-(gb-gt)*value/100)
        if prev is not None:d.line((prev,point),fill=(101,231,211,255),width=P(2))
        prev=point
    fit_text(d,pad+P(10),y+P(78),"Motion heatmap · moving pixels, not emotion or engagement",F(10),w*.56,DIM)
    lx=round(x+P(35));lr=round(right-P(50));ly=y+P(80)
    fit_text(d,x,ly-P(2),"0%",F(9),P(32),DIM)
    for i in range(max(1,lr-lx)):
        c=palette[round(255*i/max(1,lr-lx-1))][::-1]
        d.line((lx+i,ly,lx+i,ly+P(6)),fill=tuple(map(int,c))+(255,),width=1)
    fit_text(d,right,ly-P(2),f"{heatmax:g}%+",F(9),P(48),DIM,right=True)
    out=Image.alpha_composite(Image.fromarray(cv2.cvtColor(out,cv2.COLOR_BGR2RGB)).convert("RGBA"),hud).convert("RGB")
    return cv2.cvtColor(np.asarray(out),cv2.COLOR_RGB2BGR)

def run(args,cfg):
    """Standalone class mode; never enters the per-ID analysis pipeline."""
    from .telemetry import ResourceSampler,FIELDS
    from .parallel import CropWorkers,OrderedVideoWriter
    if args.max_subjects not in (None,0):raise SystemExit("Classroom mode has no subject cap; omit --max-subjects or use 0")
    if args.pipeline not in (None,"pose-first") or args.model not in (None,"rtmo"):raise SystemExit("Classroom mode uses independent RTMO + face + flow")
    if args.facial_activity or args.facial_geometry:raise SystemExit("Per-ID facial geometry flags are for individual mode; classroom exports aggregate visibility only")
    source=Path(args.input).expanduser().resolve()
    if not source.is_file():raise SystemExit(f"Input file not found: {source}")
    out=Path(args.output or f"outputs/classroom_{time.strftime('%Y%m%d_%H%M%S')}").resolve()
    if out.exists():raise SystemExit(f"Output already exists: {out}")
    device=args.device or cfg.get("device","cuda");quality=args.quality or "performance"
    threshold=float(cfg.get("keypoint_threshold",.35))
    workers_count=args.parallel_workers or 1
    if not 1<=workers_count<=4:raise SystemExit("--parallel-workers must be 1–4")
    cv2.setNumThreads(args.opencv_threads or 1)
    face_enabled=args.face is not False
    if args.classroom_landmarks and not face_enabled:raise SystemExit("--classroom-landmarks requires face detection")
    if args.classroom_flow=="raft" and args.smoke:raise SystemExit("Use DIS for smoke tests (no model downloads)")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds<=0):raise SystemExit("--max-seconds must be positive")
    cap=cv2.VideoCapture(str(source));ok,frame=cap.read()
    fps=float(args.fps if args.fps is not None else cap.get(cv2.CAP_PROP_FPS))
    if not ok or not math.isfinite(fps) or fps<=0:cap.release();raise SystemExit("Unreadable video or invalid FPS")
    h,w=frame.shape[:2];ow,oh=w+w%2,h+h%2
    roi=tuple(args.classroom_roi);grid=tuple(args.classroom_grid)
    if not (0<=roi[0]<roi[2]<=1 and 0<=roi[1]<roi[3]<=1):raise SystemExit("--classroom-roi must be X1 Y1 X2 Y2 fractions within [0,1]")
    if not all(2<=n<=6 for n in grid):raise SystemExit("--classroom-grid supports 2–6 coarse zones per axis")
    if not math.isfinite(args.classroom_heatmap_max) or not 0<args.classroom_heatmap_max<=100:raise SystemExit("--classroom-heatmap-max must be in (0,100]")
    if not math.isfinite(args.classroom_motion_threshold) or args.classroom_motion_threshold<=0:raise SystemExit("Motion threshold must be positive")
    if not math.isfinite(args.classroom_face_threshold) or not .05<=args.classroom_face_threshold<=.99:raise SystemExit("Face threshold must be 0.05–0.99")
    if not math.isfinite(args.min_face_px or 16) or (args.min_face_px or 16)<8:raise SystemExit("Face size must be >=8 original pixels")
    # Source-coordinate scene crop; detections outside ROI are not counted.
    rx1,ry1,rx2,ry2=round(roi[0]*w),round(roi[1]*h),round(roi[2]*w),round(roi[3]*h)
    if rx2-rx1<32 or ry2-ry1<32:raise SystemExit("ROI too small")
    regions=[(x1+rx1,y1+ry1,x2+rx1,y2+ry1) for x1,y1,x2,y2 in tiles(rx2-rx1,ry2-ry1,args.classroom_tiles)]
    workers=CropWorkers(workers_count)
    body=detector=landmark=None
    if not args.smoke:
        from .backend import PoseBackend
        body=PoseBackend(device,"rtmo",quality,threshold)
        body.infer(np.zeros((max(64,h//2),max(64,w//2),3),np.uint8))
        if face_enabled:
            detector=SceneFaceDetector(threshold=args.classroom_face_threshold,min_px=args.min_face_px or 16,upscale=args.classroom_upscale)
            detector.infer(np.zeros((h,w,3),np.uint8),regions[:1])
        if args.classroom_landmarks:
            from .face import FaceBackend
            landmark=FaceBackend(device,args.face_quality or "performance",workers=workers)
            landmark.preflight()
    flow=FlowBackend(args.classroom_flow,device,args.classroom_flow_size)
    # Warm-up without reading actual subject pixels, then reset temporal memory.
    blank=np.zeros((h,w,3),np.uint8);flow.update(blank);flow.update(blank);flow.previous=None
    if flow.kind=="dis":flow.model=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    out.mkdir(parents=True);intermediate=out/"annotated_mp4v.mp4"
    writer=cv2.VideoWriter(str(intermediate),cv2.VideoWriter_fourcc(*"mp4v"),fps,(ow,oh))
    if not writer.isOpened():raise RuntimeError("Cannot open MP4 writer")
    if args.async_write:writer=OrderedVideoWriter(writer,depth=4)
    sampler=ResourceSampler(interval=.5,gpu=device=="cuda" and not args.smoke).start()
    limit=max(1,int(args.max_seconds*fps)) if args.max_seconds else None
    history=deque(maxlen=max(2,round(fps*8)));profile=[];idx=0;tstart=time.perf_counter()
    executor=ThreadPoolExecutor(max_workers=3) if args.classroom_parallel else None
    try:
        with (out/"classroom.csv").open("w",newline="") as f,(out/"zones.csv").open("w",newline="") as z:
            cw=csv.writer(f);zw=csv.writer(z)
            cw.writerow(["frame","video_seconds","body_pose_observations","face_box_observations","valid_landmark_sets","moving_roi_pixels_pct"])
            zw.writerow(["frame","video_seconds","zone_row","zone_col","moving_pixels_pct"])
            while ok and (limit is None or idx<limit):
                t0=time.perf_counter();prep=enhance(frame,args.classroom_enhance);prep_ms=(time.perf_counter()-t0)*1000
                def body_job():
                    t=time.perf_counter()
                    if args.smoke:
                        from .person_first import synthetic_people
                        # 6 synthetic detections deliberately exceed the old 4-slot cap.
                        result=[d for _,d in synthetic_people(frame,idx,fps,args.smoke_dropouts) if d is not None]
                    else:result=pose_observations(body,prep,regions,threshold)
                    return result,(time.perf_counter()-t)*1000
                def face_job():
                    t=time.perf_counter()
                    if not face_enabled:return None,None,0.,None
                    if args.smoke:return 6,6 if args.classroom_landmarks else None,(time.perf_counter()-t)*1000,[]
                    boxes=detector.infer(prep,regions);valid=None
                    if landmark is not None:
                        valid=0
                        # Guard against measuring interpolated detail from tiny faces.
                        eligible=[d for d in boxes if min(d.box[2]-d.box[0],d.box[3]-d.box[1])>=48]
                        if eligible:
                            # Use original pixels, never enhanced/artificial detail for landmarks.
                            b=[list(d.box) for d in eligible]
                            p,s=workers.infer(landmark.model,frame,b)
                            p,s=np.asarray(p),np.asarray(s)
                            if p.shape!=(len(b),106,2) or s.shape!=(len(b),106):raise RuntimeError("Unexpected face landmark shape")
                            valid=int(np.sum(np.sum(np.isfinite(p).all(2)&(s>=.45),axis=1)>=60))
                    return len(boxes),valid,(time.perf_counter()-t)*1000,boxes
                def motion_job():
                    t=time.perf_counter();result=flow.update(frame)
                    z,mean=zone_motion(result,frame.shape,fps,grid,roi,args.classroom_motion_threshold)
                    return z,mean,(time.perf_counter()-t)*1000
                jobs=(body_job,face_job,motion_job)
                if executor:
                    futures=[executor.submit(job) for job in jobs];(poses,pms),(faces,landmarks,fms,face_boxes),(zones,mean,mms)=[x.result() for x in futures]
                else:(poses,pms),(faces,landmarks,fms,face_boxes),(zones,mean,mms)=[job() for job in jobs]
                # No fallback to stale poses/faces. Count observations, not identities.
                history.append(mean);ts=idx/fps
                counts=(len(poses),faces,landmarks,mean)
                cw.writerow([idx,f"{ts:.4f}",*["" if a is None else a for a in counts]])
                for k,value in enumerate(zones):zw.writerow([idx,f"{ts:.4f}",k//grid[0]+1,k%grid[0]+1,"" if value is None else f"{value:.5f}"])
                latest=sampler.latest() or {};g=latest.get("gpu_util_pct");v=latest.get("vram_used_mib")
                proc=idx/max(time.perf_counter()-tstart,1e-7);rss=latest.get("process_rss_mib")
                stats=dict(fps=f"{proc:.1f} / {fps:.0f}",pose=f"{pms:.1f} ms",face=f"{fms:.1f} ms" if face_enabled else "OFF",flow=f"{mms:.1f} ms",gpu=f"{g:.0f}% / {v/1024:.1f}G" if g is not None and v is not None else "N/A",ram=f"{rss/1024:.2f}G" if rss is not None else "N/A")
                rt=time.perf_counter();display=render(frame,counts,zones,grid,roi,history,stats,ts,args.smoke,poses=poses if args.classroom_debug_detections else None,face_boxes=face_boxes if args.classroom_debug_detections else None,threshold=threshold,heatmax=args.classroom_heatmap_max)
                if (ow,oh)!=(w,h):display=cv2.copyMakeBorder(display,0,oh-h,0,ow-w,cv2.BORDER_CONSTANT)
                render_ms=(time.perf_counter()-rt)*1000
                writer.write(display);idx+=1
                if limit is not None and idx>=limit:ok=False
                else:ok,frame=cap.read()
                profile.append(dict(frame=idx-1,enhance_ms=prep_ms,pose_ms=pms,face_ms=fms,flow_ms=mms,render_ms=render_ms,loop_ms=(time.perf_counter()-t0)*1000))
                if idx%max(1,round(fps*2))==0:print(f"Frame {idx} | poses {counts[0]} | faces {faces} | {idx/max(time.perf_counter()-tstart,1e-7):.1f} FPS",flush=True)
    finally:
        cap.release()
        if executor:executor.shutdown(wait=True)
        writer.release();workers.close();sampler.close()
    wall=time.perf_counter()-tstart
    if args.async_write and len(writer.encode_ms)!=idx:raise RuntimeError("Unexpected encoded frame count")
    if not idx:raise RuntimeError("No processed frames")
    with (out/"profile.csv").open("w",newline="") as f:
        p=csv.DictWriter(f,fieldnames=list(profile[0]));p.writeheader();p.writerows(profile)
    with (out/"telemetry.csv").open("w",newline="") as f:
        p=csv.DictWriter(f,fieldnames=FIELDS);p.writeheader();p.writerows(sampler.samples)
    final=out/"annotated.mp4"
    if not args.no_h264 and shutil.which("ffmpeg"):
        r=subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-i",str(intermediate),"-an","-c:v","libx264","-preset","fast","-crf","18","-pix_fmt","yuv420p",str(final)])
        if r.returncode==0:intermediate.unlink()
        else:final.unlink(missing_ok=True);final=intermediate
    else:final=intermediate
    sha=hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):sha.update(chunk)
    summary=dict(version=__version__,mode="classroom",synthetic_smoke_test=args.smoke,source_file=source.name,source_sha256=sha.hexdigest(),source_fps=fps,source_resolution=[w,h],frames_processed=idx,processing_fps=idx/wall,video=final.name,quality=quality,device=device,pose_providers=body.providers if body else [],face_detector="YuNet" if face_enabled else None,landmarks=bool(args.classroom_landmarks),enhancement=args.classroom_enhance,tiles=args.classroom_tiles,region_count=len(regions),flow=args.classroom_flow,roi=roi,grid=grid,heatmap_display_max_pct=args.classroom_heatmap_max,debug_detections=args.classroom_debug_detections,motion_threshold_pct_diagonal_per_second=args.classroom_motion_threshold,parallel=args.classroom_parallel,hardware=sampler.summary(),note="Counts are frame observations, not unique people or coverage estimates. Motion is fraction of ROI pixels with local temporal change and flow above threshold; camera perspective, lighting, motion blur and compression affect it. No emotion, identity or engagement inference.")
    (out/"benchmark.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2));print("Complete:",out)
