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

def pose_candidates(engine,frame,regions):
    out=[]
    for x1,y1,x2,y2 in regions:
        for d in engine.infer(frame[y1:y2,x1:x2]):
            offset=np.array([x1,y1])
            p=d.points+offset;b=d.box+np.tile(offset,2)
            box=clip_box(b,frame.shape[1],frame.shape[0])
            if box is not None:
                out.append(Detection(p,d.scores,np.asarray(box,float),d.confidence))
    return out

def pose_observations(engine,frame,regions,threshold):
    return merge_poses(pose_candidates(engine,frame,regions),threshold)

class TilePool:
    """Independent model instances, ordered candidate union; no frame skipping."""
    def __init__(self,engines):
        if not engines:raise ValueError("At least one engine required")
        self.engines=list(engines)
        self.pool=ThreadPoolExecutor(max_workers=len(engines)) if len(engines)>1 else None
    def scan(self,frame,regions,collect):
        if self.pool is None:return collect(self.engines[0],frame,regions)
        # Assign disjoint tile groups. Preserve source tile order for deterministic NMS.
        def job(engine,group):
            return [(i,collect(engine,frame,[region])) for i,region in group]
        groups=[list(enumerate(regions))[i::len(self.engines)] for i in range(len(self.engines))]
        futures=[self.pool.submit(job,engine,group) for engine,group in zip(self.engines,groups) if group]
        indexed=[item for future in futures for item in future.result()]
        return [d for _,result in sorted(indexed,key=lambda pair:pair[0]) for d in result]
    def close(self):
        if self.pool:self.pool.shutdown(wait=True)

class SceneFaceDetector:
    """Independent YuNet scan; no person ROI, face matching or tracking."""
    def __init__(self,path=YUNET_PATH,threshold=.60,min_px=16,max_side=1280,upscale=1):
        if not Path(path).is_file():raise FileNotFoundError("YuNet missing; run python scripts/setup_face.py")
        self.det=cv2.FaceDetectorYN.create(str(path),"",(320,320),threshold,.3,5000)
        self.min_px=min_px;self.max_side=max_side;self.upscale=upscale
    def candidates(self,frame,regions):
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
        return out
    def infer(self,frame,regions):
        return merge_faces(self.candidates(frame,regions))

def face_candidates(engine,frame,regions):
    return engine.candidates(frame,regions)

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

class MotionDisplayEMA:
    """Video-time display-only smoothing. Missing samples reset their channel."""
    def __init__(self,fps,seconds):
        self.alpha=1. if seconds<=0 else -math.expm1(-1./(fps*seconds))
        self.previous=[]
    def update(self,values):
        old=self.previous if len(self.previous)==len(values) else [None]*len(values)
        result=[]
        for v,p in zip(values,old):
            if v is None or not np.isfinite(v):result.append(None)
            elif p is None:result.append(float(v))
            else:result.append(float(p+self.alpha*(v-p)))
        self.previous=result
        return list(result)

def smooth_motion_overlay(out,zones,grid,roi,heatmax,opacity=.75):
    """Interpolate coarse measurements into a soft display, not new data.

    Missing cells are transparent and cannot be treated as zero. Zero movement
    is transparent; fixed color/opacity scale is independent of frame extrema.
    """
    h,w=out.shape[:2];cols,rows=grid;x1,y1,x2,y2=roi
    a,b=round(x1*w),round(x2*w);u,v=round(y1*h),round(y2*h)
    if a>=b or u>=v:return
    values=np.asarray([np.nan if x is None else x for x in zones],dtype=np.float32).reshape(rows,cols)
    valid=np.isfinite(values).astype(np.float32)
    if not valid.any():return
    # Do interpolation at bounded resolution for speed, then scale display.
    sw,sh=min(320,b-a),min(240,v-u)
    weights=cv2.resize(valid,(sw,sh),interpolation=cv2.INTER_LINEAR)
    field=cv2.resize(np.nan_to_num(values,nan=0.),(sw,sh),interpolation=cv2.INTER_LINEAR)
    sigma=max(.5,min(sw/cols,sh/rows)*.12)
    weights=cv2.GaussianBlur(weights,(0,0),sigma)
    field=cv2.GaussianBlur(field,(0,0),sigma)
    field=np.divide(field,weights,out=np.zeros_like(field),where=weights>1e-6)
    intensity=np.clip(field/heatmax,0,1)
    nearest=cv2.resize(valid,(sw,sh),interpolation=cv2.INTER_NEAREST)
    alpha=opacity*np.sqrt(intensity)*np.clip(weights,0,1)*nearest
    color=cv2.applyColorMap(np.rint(intensity*255).astype(np.uint8),cv2.COLORMAP_TURBO)
    # Interpolate premultiplied color, not hue from transparent zero cells.
    premul=color.astype(np.float32)*alpha[:,:,None]
    alpha=cv2.resize(alpha,(b-a,v-u),interpolation=cv2.INTER_LINEAR)
    premul=cv2.resize(premul,(b-a,v-u),interpolation=cv2.INTER_LINEAR)
    tile=out[u:v,a:b]
    tile[:]=np.clip(tile.astype(np.float32)*(1-alpha[:,:,None])+premul,0,255).astype(np.uint8)

def zone_face_counts(boxes,shape,grid,roi):
    """Count current face-box observations by coarse image-space zone.

    No attendance denominator, person IDs, or predicted emotional state.
    None means detector disabled/unavailable; an empty list is observed zero.
    """
    cols,rows=grid
    if boxes is None:return [None]*(cols*rows)
    h,w=shape[:2];x1,y1,x2,y2=roi
    result=[0]*(cols*rows)
    for face in boxes:
        a,b,c,d=face.box;x=(a+c)/(2*w);y=(b+d)/(2*h)
        if x1<=x<x2 and y1<=y<y2:
            col=min(cols-1,int((x-x1)/(x2-x1)*cols))
            row=min(rows-1,int((y-y1)/(y2-y1)*rows))
            result[row*cols+col]+=1
    return result

def zone_dock_layout(w,h,n,scale,show_cards=True):
    """Keep one compact strip on landscape 12-zone video. Wrap if needed."""
    p=lambda x:max(1,round(x*scale))
    pad=p(10);inset=p(6);gap=p(3)
    summary_h=max(30,p(30));legend_h=max(12,p(12));card_h=max(34,p(36))
    avail=w-2*(pad+inset)
    columns=max(1,min(n,int((avail+gap)/max(71,p(88)+gap))))
    rows=math.ceil(n/columns) if show_cards else 0
    height=2*inset+summary_h+legend_h+rows*(card_h+gap)
    # Tiny videos / many zones: retain CSV and heatmap, don't hide the scene.
    if rows and height>h*.38:rows=0;height=2*inset+summary_h+legend_h
    return pad,inset,gap,summary_h,legend_h,card_h,columns,rows,height

def render(frame,counts,zones,grid,roi,history,stats,timestamp,smoke=False,poses=None,face_boxes=None,threshold=.35,heatmax=8.,zone_faces=None,zone_cards=True,heatmap_style="smooth",smooth_seconds=.75,heatmap_opacity=.75):
    """Class-level only: coarse motion heatmap, aggregate counts and timeline."""
    from PIL import Image,ImageDraw
    from .overlay import panel,fit_text,txt,WHITE,DIM
    h,w=frame.shape[:2];s=max(.25,min(2.,w/1280,h/420));P=lambda n:max(1,round(n*s));F=lambda n:max(8,round(n*s))
    out=frame.copy();cols,rows=grid;x1,y1,x2,y2=roi
    xs=np.round(np.linspace(x1*w,x2*w,cols+1)).astype(int);ys=np.round(np.linspace(y1*h,y2*h,rows+1)).astype(int)
    # Fixed display scale, no adaptive contrast that makes static areas look active.
    palette=cv2.applyColorMap(np.arange(256,dtype=np.uint8).reshape(-1,1),cv2.COLORMAP_TURBO).reshape(-1,3)
    if heatmap_style=="smooth":
        smooth_motion_overlay(out,zones,grid,roi,heatmax,heatmap_opacity)
    else:
        for r in range(rows):
            for c in range(cols):
                value=zones[r*cols+c]
                a,b=xs[c],xs[c+1];u,v=ys[r],ys[r+1]
                if b<=a or v<=u:continue
                if value is not None:
                    color=palette[int(np.clip(value/heatmax,0,1)*255)]
                    tile=out[u:v,a:b];blend=np.empty_like(tile);blend[:]=color
                    alpha=heatmap_opacity*math.sqrt(min(1,max(0,value)/heatmax))
                    cv2.addWeighted(tile,1-alpha,blend,alpha,0,dst=tile)
                cv2.rectangle(out,(a,u),(b-1,v-1),(160,155,145),1)
    # Optional debugging overlay of current, unlabeled detections only.
    from .overlay import draw_skeleton,corner_box
    from types import SimpleNamespace
    for pose in poses or []:
        draw_skeleton(out,SimpleNamespace(detection=pose),threshold,s,False,None,(90,225,199))
    for face in face_boxes or []:corner_box(out,face.box,(255,185,100),s,.20)
    hud=Image.new("RGBA",(w,h),(0,0,0,0));d=ImageDraw.Draw(hud)
    pad,inset,gap,summary_h,legend_h,card_h,card_cols,card_rows,bottom=zone_dock_layout(w,h,len(zones),s,zone_cards)
    top=P(50);y=h-pad-bottom
    # Tiny zone labels link the heatmap cells to the strip without subject IDs.
    for r in range(rows):
        for c in range(cols):
            zx=xs[c]+P(4);zy=max(ys[r]+P(4),pad+top+P(3))
            if zy+P(15)>=min(ys[r+1],y) or xs[c+1]-zx<P(26):continue
            d.rounded_rectangle((zx,zy,zx+P(30),zy+P(15)),radius=P(3),fill=(14,24,32,175))
            fit_text(d,zx+P(3),zy+P(1),f"Z{r*cols+c+1:02d}",F(9),P(24),DIM,True)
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
    # One compact class summary row, a small timeline, and a zone-card strip.
    start=pad+inset;right=w-pad-inset;inner=right-start
    metrics=[("Body poses",counts[0]),("Face boxes",counts[1]),("Landmark sets",counts[2]),
             ("Moving pixels",None if counts[3] is None else f"{counts[3]:.1f}%")]
    summary_y=y+inset
    cw=inner*.62/4
    for i,(label,value) in enumerate(metrics):
        x=start+i*cw
        fit_text(d,x,summary_y,label,F(10),cw-P(6),DIM)
        fit_text(d,x,summary_y+max(11,P(12)),"N/A" if value is None else str(value),F(16),cw-P(6),(100,222,204),True)
    x=start+inner*.65
    fit_text(d,x,summary_y,"SCENE MOTION · % ROI",F(9),right-x,DIM,True)
    gl,gt,gr,gb=x,summary_y+max(13,P(14)),right,summary_y+summary_h-P(4)
    for f in (0,.5,1):d.line((gl,gt+max(1,gb-gt)*f,gr,gt+max(1,gb-gt)*f),fill=(91,110,126,100),width=1)
    prev=None
    for i,value in enumerate(history):
        if value is None:prev=None;continue
        point=(gl+(gr-gl)*i/max(1,len(history)-1),gb-max(1,gb-gt)*value/100)
        if prev is not None:d.line((prev,point),fill=(101,231,211,255),width=P(2))
        prev=point
    card_y=summary_y+summary_h
    if card_rows:
        card_w=(inner-gap*(card_cols-1))/card_cols
        for k,value in enumerate(zones):
            cx=start+(k%card_cols)*(card_w+gap);cy=card_y+(k//card_cols)*(card_h+gap)
            face_n=zone_faces[k] if zone_faces is not None else None
            # Label matches heatmap row-major grid; color only denotes motion.
            rgb=tuple(map(int,palette[int(np.clip((value or 0)/heatmax,0,1)*255)][::-1])) if value is not None else DIM
            d.rounded_rectangle((cx,cy,cx+card_w,cy+card_h),radius=P(5),fill=(23,35,46,240),outline=(90,112,130,110),width=1)
            p5=max(3,P(5));tx=cx+p5;tr=cx+card_w-p5
            fit_text(d,tx,cy+P(3),f"Z{k+1:02d}",F(10),card_w*.40,WHITE,True)
            fit_text(d,tr,cy+P(3),"F —" if face_n is None else f"F {face_n}",F(9),card_w*.43,DIM,right=True)
            fit_text(d,tx,cy+max(12,P(13)),"N/A" if value is None else f"{value:.1f}%",F(12),card_w-2*p5,WHITE if value is not None else DIM,True)
            bx=tx;by=cy+card_h-max(5,P(7));bw=tr-bx
            d.rounded_rectangle((bx,by,tr,by+P(3)),radius=P(2),fill=(58,71,83,255))
            if value is not None and value>0:
                end=bx+min(1,value/heatmax)*bw
                d.rounded_rectangle((bx,by,max(bx+1,end),by+P(3)),radius=P(2),fill=rgb+(255,))
    legend_y=card_y+card_rows*(card_h+gap)
    temporal=f"EMA {smooth_seconds:g}s" if smooth_seconds>0 else "RAW"
    note=(f"Motion {temporal} · interpolated display · F = current face boxes" if heatmap_style=="smooth" else f"Motion {temporal} · F = current face boxes") if card_rows else f"Motion {temporal} · raw zones in CSV"
    fit_text(d,start,legend_y+P(1),note,F(9),inner*.66,DIM)
    lx=round(start+inner*.70+P(21));lr=round(right-P(42));ly=legend_y+P(4)
    if lr>lx:
        fit_text(d,lx-P(22),legend_y,"0%",F(9),P(22),DIM)
        for i in range(lr-lx):
            c=palette[round(255*i/max(1,lr-lx-1))][::-1]
            d.line((lx+i,ly,lx+i,ly+P(5)),fill=tuple(map(int,c))+(255,),width=1)
        fit_text(d,right,legend_y,f"{heatmax:g}%+",F(9),P(40),DIM,right=True)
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
    if not math.isfinite(args.classroom_heatmap_smooth_seconds) or not 0<=args.classroom_heatmap_smooth_seconds<=10:raise SystemExit("--classroom-heatmap-smooth-seconds must be 0–10")
    if not math.isfinite(args.classroom_heatmap_opacity) or not 0<=args.classroom_heatmap_opacity<=1:raise SystemExit("--classroom-heatmap-opacity must be 0–1")
    if not math.isfinite(args.classroom_heatmap_max) or not 0<args.classroom_heatmap_max<=100:raise SystemExit("--classroom-heatmap-max must be in (0,100]")
    if not math.isfinite(args.classroom_motion_threshold) or args.classroom_motion_threshold<=0:raise SystemExit("Motion threshold must be positive")
    if not math.isfinite(args.classroom_face_threshold) or not .05<=args.classroom_face_threshold<=.99:raise SystemExit("Face threshold must be 0.05–0.99")
    if not math.isfinite(args.min_face_px or 16) or (args.min_face_px or 16)<8:raise SystemExit("Face size must be >=8 original pixels")
    # Source-coordinate scene crop; detections outside ROI are not counted.
    rx1,ry1,rx2,ry2=round(roi[0]*w),round(roi[1]*h),round(roi[2]*w),round(roi[3]*h)
    if rx2-rx1<32 or ry2-ry1<32:raise SystemExit("ROI too small")
    def scene_regions(n):
        return [(x1+rx1,y1+ry1,x2+rx1,y2+ry1) for x1,y1,x2,y2 in tiles(rx2-rx1,ry2-ry1,n)]
    pose_tiles=args.classroom_pose_tiles or args.classroom_tiles
    face_tiles=args.classroom_face_tiles or args.classroom_tiles
    regions=scene_regions(pose_tiles);face_regions=scene_regions(face_tiles)
    pose_workers=min(args.classroom_pose_workers,len(regions))
    face_workers=min(args.classroom_face_workers,len(face_regions)) if face_enabled else 0
    workers=CropWorkers(workers_count)
    body=detector=landmark=None
    body_pool=face_pool=None
    if not args.smoke:
        from .backend import PoseBackend
        # Separate initialized sessions/wrappers; don't share mutable RTMLib state.
        bodies=[]
        for _ in range(pose_workers):
            engine=PoseBackend(device,"rtmo",quality,threshold)
            engine.infer(np.zeros((max(64,h//2),max(64,w//2),3),np.uint8))
            bodies.append(engine)
        body=bodies[0];body_pool=TilePool(bodies)
        if face_enabled:
            detectors=[]
            for _ in range(face_workers):
                engine=SceneFaceDetector(threshold=args.classroom_face_threshold,min_px=args.min_face_px or 16,upscale=args.classroom_upscale)
                engine.infer(np.zeros((h,w,3),np.uint8),face_regions[:1])
                detectors.append(engine)
            detector=detectors[0];face_pool=TilePool(detectors)
        if args.classroom_landmarks:
            from .face import FaceBackend
            landmark=FaceBackend(device,args.face_quality or "performance",workers=workers)
            landmark.preflight()
    print(f"Pose: {len(regions)} regions / {pose_workers} workers | Face: {len(face_regions) if face_enabled else 0} regions / {face_workers} workers | Async render: {args.classroom_async_render}",flush=True)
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
    display_ema=MotionDisplayEMA(fps,args.classroom_heatmap_smooth_seconds)
    executor=ThreadPoolExecutor(max_workers=3) if args.classroom_parallel else None
    render_executor=ThreadPoolExecutor(max_workers=1) if args.classroom_async_render else None
    pending=None
    def render_write(source_frame,display_counts,display_zones,display_history,stats,ts,poses,face_boxes,zone_faces):
        rt=time.perf_counter()
        display=render(source_frame,display_counts,display_zones,grid,roi,display_history,stats,ts,args.smoke,poses=poses if args.classroom_debug_detections else None,face_boxes=face_boxes if args.classroom_debug_detections else None,threshold=threshold,heatmax=args.classroom_heatmap_max,zone_faces=zone_faces,zone_cards=args.classroom_zone_cards,heatmap_style=args.classroom_heatmap_style,smooth_seconds=args.classroom_heatmap_smooth_seconds,heatmap_opacity=args.classroom_heatmap_opacity)
        if (ow,oh)!=(w,h):display=cv2.copyMakeBorder(display,0,oh-h,0,ow-w,cv2.BORDER_CONSTANT)
        render_ms=(time.perf_counter()-rt)*1000
        wt=time.perf_counter();writer.write(display)
        return render_ms,(time.perf_counter()-wt)*1000
    def complete_render(item):
        future,record=item
        record["render_ms"],record["write_submit_ms"]=future.result()
    try:
        with (out/"classroom.csv").open("w",newline="") as f,(out/"zones.csv").open("w",newline="") as z:
            cw=csv.writer(f);zw=csv.writer(z)
            cw.writerow(["frame","video_seconds","body_pose_observations","face_box_observations","valid_landmark_sets","moving_roi_pixels_pct"])
            zw.writerow(["frame","video_seconds","zone_row","zone_col","moving_pixels_pct","face_box_observations"])
            while ok and (limit is None or idx<limit):
                t0=time.perf_counter();prep=enhance(frame,args.classroom_enhance);prep_ms=(time.perf_counter()-t0)*1000
                def body_job():
                    t=time.perf_counter()
                    if args.smoke:
                        from .person_first import synthetic_people
                        # 6 synthetic detections deliberately exceed the old 4-slot cap.
                        result=[d for _,d in synthetic_people(frame,idx,fps,args.smoke_dropouts) if d is not None]
                    else:
                        result=merge_poses(body_pool.scan(prep,regions,pose_candidates),threshold)
                        if args.classroom_dual_pass and args.classroom_enhance!="none":
                            result=merge_poses(result+merge_poses(body_pool.scan(frame,regions,pose_candidates),threshold),threshold)
                    return result,(time.perf_counter()-t)*1000
                def face_job():
                    t=time.perf_counter()
                    if not face_enabled:return None,None,0.,None
                    if args.smoke:
                        # Synthetic boxes correspond only to fixture coordinates, never faces.
                        coords=[(.125,.35),(.375,.35),(.625,.35),(.875,.35),(.36,.11),(.65,.11)]
                        boxes=[FaceBox((int((x-.02)*w),int((y-.035)*h),int((x+.02)*w),int((y+.035)*h)),.9) for x,y in coords]
                        boxes=[b for b in boxes if rx1<=(b.box[0]+b.box[2])/2<rx2 and ry1<=(b.box[1]+b.box[3])/2<ry2]
                        return len(boxes),len(boxes) if args.classroom_landmarks else None,(time.perf_counter()-t)*1000,boxes
                    boxes=merge_faces(face_pool.scan(prep,face_regions,face_candidates));valid=None
                    if args.classroom_dual_pass and args.classroom_enhance!="none":
                        boxes=merge_faces(boxes+merge_faces(face_pool.scan(frame,face_regions,face_candidates)))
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
                display_values=display_ema.update([*zones,mean]);display_zones=display_values[:-1];display_mean=display_values[-1]
                history.append(display_mean);ts=idx/fps
                counts=(len(poses),faces,landmarks,mean)
                cw.writerow([idx,f"{ts:.4f}",*["" if a is None else a for a in counts]])
                zone_faces=zone_face_counts(face_boxes,frame.shape,grid,roi)
                for k,value in enumerate(zones):zw.writerow([idx,f"{ts:.4f}",k//grid[0]+1,k%grid[0]+1,"" if value is None else f"{value:.5f}","" if zone_faces[k] is None else zone_faces[k]])
                latest=sampler.latest() or {};g=latest.get("gpu_util_pct");v=latest.get("vram_used_mib")
                proc=idx/max(time.perf_counter()-tstart,1e-7);rss=latest.get("process_rss_mib")
                stats=dict(fps=f"{proc:.1f} / {fps:.0f}",pose=f"{pms:.1f} ms",face=f"{fms:.1f} ms" if face_enabled else "OFF",flow=f"{mms:.1f} ms",gpu=f"{g:.0f}% / {v/1024:.1f}G" if g is not None and v is not None else "N/A",ram=f"{rss/1024:.2f}G" if rss is not None else "N/A")
                record=dict(frame=idx,enhance_ms=prep_ms,pose_ms=pms,face_ms=fms,flow_ms=mms,render_ms=None,write_submit_ms=None,loop_ms=None)
                render_args=(frame,(counts[0],counts[1],counts[2],display_mean),list(display_zones),tuple(history),stats,ts,poses,face_boxes,zone_faces)
                if render_executor:
                    if pending is not None:complete_render(pending)
                    pending=(render_executor.submit(render_write,*render_args),record)
                else:record["render_ms"],record["write_submit_ms"]=render_write(*render_args)
                idx+=1
                if limit is not None and idx>=limit:ok=False
                else:ok,frame=cap.read()
                record["loop_ms"]=(time.perf_counter()-t0)*1000;profile.append(record)
                if idx%max(1,round(fps*2))==0:print(f"Frame {idx} | poses {counts[0]} | faces {faces} | {idx/max(time.perf_counter()-tstart,1e-7):.1f} FPS",flush=True)
        if pending is not None:complete_render(pending)
    finally:
        cap.release()
        if render_executor:render_executor.shutdown(wait=True)
        if executor:executor.shutdown(wait=True)
        if body_pool:body_pool.close()
        if face_pool:face_pool.close()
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
    stage_ms={key:{"median":float(np.median([r[key] for r in profile])),"p95":float(np.percentile([r[key] for r in profile],95))} for key in ("enhance_ms","pose_ms","face_ms","flow_ms","render_ms","write_submit_ms","loop_ms")}
    summary=dict(version=__version__,mode="classroom",synthetic_smoke_test=args.smoke,source_file=source.name,source_sha256=sha.hexdigest(),source_fps=fps,source_resolution=[w,h],frames_processed=idx,processing_fps=idx/wall,video=final.name,quality=quality,device=device,pose_providers=body.providers if body else [],face_detector="YuNet" if face_enabled else None,landmarks=bool(args.classroom_landmarks),enhancement=args.classroom_enhance,tiles=args.classroom_tiles,region_count=len(regions),pose_tiles=pose_tiles,face_tiles=face_tiles,pose_regions=len(regions),face_regions=len(face_regions) if face_enabled else 0,pose_workers=pose_workers,face_workers=face_workers,async_render=args.classroom_async_render,stage_ms=stage_ms,flow=args.classroom_flow,roi=roi,grid=grid,heatmap_display_max_pct=args.classroom_heatmap_max,heatmap_opacity=args.classroom_heatmap_opacity,heatmap_style=args.classroom_heatmap_style,heatmap_smooth_seconds=args.classroom_heatmap_smooth_seconds,dual_pass=args.classroom_dual_pass,debug_detections=args.classroom_debug_detections,zone_cards=args.classroom_zone_cards,motion_threshold_pct_diagonal_per_second=args.classroom_motion_threshold,parallel=args.classroom_parallel,hardware=sampler.summary(),note="Counts are frame observations, not unique people or coverage estimates. Motion is fraction of ROI pixels with local temporal change and flow above threshold; camera perspective, lighting, motion blur and compression affect it. No emotion, identity or engagement inference.")
    (out/"benchmark.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2));print("Complete:",out)
