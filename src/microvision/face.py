"""Experimental pose-linked face geometry only. No identity or expression classification."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import math
import threading
import time
import cv2
import numpy as np

FACE_MODELS={
    "lightweight":"rtmpose-t_simcc-face6_pt-in1k_120e-256x256-df79d9a5_20230529.zip",
    "balanced":"rtmpose-s_simcc-face6_pt-in1k_120e-256x256-d779fdef_20230529.zip",
    "performance":"rtmpose-m_simcc-face6_pt-in1k_120e-256x256-72a37400_20230529.zip",
}
FACE_BASE="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
YUNET_PATH=Path(__file__).resolve().parents[2]/"models/face_detection_yunet_2023mar.onnx"
# Generic face proportions, in camera-style x-right, y-down, z-away coordinates.
# These are NOT subject-specific calibration or metric anatomy.
TEMPLATE=np.array([[-30,-25,-5],[30,-25,-5],[0,0,-30],
                   [-22,25,-8],[22,25,-8]],dtype=np.float64)

@dataclass
class FaceObservation:
    box: tuple
    points: np.ndarray
    scores: np.ndarray
    detection_score: float
    count: int
    yaw: float | None
    pitch: float | None
    roll: float | None

def clip_box(box,w,h):
    x1,y1,x2,y2=box
    b=(max(0,int(math.floor(x1))),max(0,int(math.floor(y1))),
       min(w,int(math.ceil(x2))),min(h,int(math.ceil(y2))))
    return b if b[2]>b[0] and b[3]>b[1] else None

def head_roi(track,shape,threshold=.35):
    """Conservative body-linked search region; no appearance matching."""
    h,w=shape[:2]
    p,s=track.detection.points,track.detection.scores
    valid=lambda i: i<len(p) and s[i]>=threshold and np.isfinite(p[i]).all()
    core=[i for i in (0,1,2) if valid(i)]
    if not core:
        core=[i for i in (3,4) if valid(i)]
        if len(core)<2:return None
    anchor=np.mean(p[core],axis=0)
    sizes=[24.]
    for a,b,mult in ((1,2,2.2),(3,4,1.0),(5,6,.60)):
        if valid(a) and valid(b):sizes.append(float(np.linalg.norm(p[a]-p[b]))*mult)
    estimate=max(sizes)
    side=max(64.,estimate*2.2)
    # Center below the eye/nose centroid slightly; allow looking down / tilted heads.
    center=anchor+np.array([0.,.10*estimate])
    roi=clip_box((* (center-side/2),* (center+side/2)),w,h)
    return (roi,anchor) if roi is not None else None

def person_box_head_roi(track,shape):
    """Broad upper-body search hint for a current detector box without pose.
    This is spatial only; ambiguous faces must be rejected by detector gates.
    """
    x1,y1,x2,y2=track.detection.box
    width=x2-x1;height=y2-y1
    if width<12 or height<20:return None
    anchor=np.array([(x1+x2)/2,y1+min(.18*height,.42*width)])
    side=max(width*1.12,height*.45,40.)
    c=np.array([(x1+x2)/2,y1+side*.40])
    roi=clip_box((c[0]-side/2,c[1]-side/2,c[0]+side/2,c[1]+side/2),shape[1],shape[0])
    return (roi,anchor) if roi is not None else None

def box_iou(a,b):
    x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    area=x*y
    return area/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area)

def candidate_from_yunet(row,roi,anchor,min_face_px,shape):
    """Convert 320x320 detector output into scene coordinates and gate proximity."""
    x1,y1,x2,y2=roi; sx=(x2-x1)/320.; sy=(y2-y1)/320.
    r=np.asarray(row,dtype=float)
    if len(r)<15 or not np.isfinite(r[:15]).all():return None
    x,y,bw,bh=r[:4]
    if bw<=0 or bh<=0 or min(bw*sx,bh*sy)<min_face_px:return None
    b=clip_box((x1+x*sx,y1+y*sy,x1+(x+bw)*sx,y1+(y+bh)*sy),shape[1],shape[0])
    if b is None or min(b[2]-b[0],b[3]-b[1])<min_face_px:return None
    points=r[4:14].reshape(5,2)*np.array([sx,sy])+np.array([x1,y1])
    # Proximity to visible pose head, plus anchor inside an expanded face box.
    span=max(b[2]-b[0],b[3]-b[1]); margin=.20*span
    if not (b[0]-margin<=anchor[0]<=b[2]+margin and b[1]-margin<=anchor[1]<=b[3]+margin):return None
    distance=float(np.linalg.norm(anchor-points[2]))/span
    if distance>.58:return None
    return distance+.15*(1-float(r[14])),b,points,float(r[14])

def estimate_angles(points,frame_shape):
    """Approximate orientation from five detected feature points and a generic
    3D face template. Intrinsics are assumed, not calibrated. Reject weak fits.
    """
    p=np.asarray(points,dtype=np.float64).reshape(5,2)
    if not np.isfinite(p).all():return None,None,None
    # YuNet provides two eyes, nose, two mouth corners. Sort pairs image-x.
    eyes=p[:2][np.argsort(p[:2,0])]
    mouth=p[3:5][np.argsort(p[3:5,0])]
    q=np.vstack((eyes,p[2],mouth))
    eye_dist=float(np.linalg.norm(eyes[1]-eyes[0]))
    if eye_dist<10:return None,None,None
    roll=float(np.degrees(np.arctan2(*(eyes[1]-eyes[0])[::-1])))
    # Roll is directly measured in the image; yaw/pitch are approximate PnP.
    h,w=frame_shape[:2]; focal=float(max(h,w))
    k=np.array([[focal,0,w/2],[0,focal,h/2],[0,0,1]],dtype=np.float64)
    try:
        ok,rvec,tvec=cv2.solvePnP(TEMPLATE,q,k,None,flags=cv2.SOLVEPNP_SQPNP)
        if not ok or not np.isfinite(rvec).all() or not np.isfinite(tvec).all() or tvec[2,0]<=0:return None,None,roll
        rot,_=cv2.Rodrigues(rvec)
        proj,_=cv2.projectPoints(TEMPLATE,rvec,tvec,k,None)
        error=float(np.sqrt(np.mean(np.sum((proj.reshape(-1,2)-q)**2,axis=1))))/eye_dist
        pitch,yaw,_=cv2.RQDecomp3x3(rot)[0]
        if error>.16 or abs(pitch)>75 or abs(yaw)>75:return None,None,roll
        return float(yaw),float(pitch),roll
    except cv2.error:
        return None,None,roll

class FaceBackend:
    """YuNet on CPU; RTMPose-Face on requested ONNX Runtime device."""
    def __init__(self,device,quality="performance",min_face_px=28,threshold=.45,detector_path=YUNET_PATH,detector_threshold=.75,hint_frames=0,workers=None):
        import onnxruntime as ort
        if not hasattr(ort,"disable_telemetry_events"):
            raise RuntimeError("ORT telemetry opt-out unavailable")
        ort.disable_telemetry_events()
        path=Path(detector_path)
        if not path.is_file():
            raise FileNotFoundError(f"YuNet model missing: {path}. Run python scripts/setup_face.py.")
        self.det=cv2.FaceDetectorYN.create(str(path),"",(320,320),detector_threshold,.3,20)
        self.workers=workers
        self._detector_args=(str(path),"",(320,320),detector_threshold,.3,20)
        self._worker_local=threading.local()
        self.last_detection_ms=0.
        self.last_landmark_ms=0.
        self.hint_frames=max(0,hint_frames)
        self.hints={}
        from rtmlib import RTMPose
        self.url=FACE_BASE+FACE_MODELS[quality]
        self.model=RTMPose(onnx_model=self.url,model_input_size=(256,256),
                           backend="onnxruntime",device=device,to_openpose=False)
        self.providers=[]
        for obj in vars(self.model).values():
            fn=getattr(obj,"get_providers",None)
            if callable(fn):self.providers.append(fn())
        if device=="cuda" and (not self.providers or any("CUDAExecutionProvider" not in p for p in self.providers)):
            raise RuntimeError(f"Face model CUDA session could not be verified: {self.providers}")
        self.threshold=threshold
        self.min_face_px=min_face_px
        self.detector_sha256=hashlib.sha256(path.read_bytes()).hexdigest()

    def _det_for_worker(self):
        if getattr(getattr(self,"workers",None),"workers",1)==1:return self.det
        local=self._worker_local
        if not hasattr(local,"det"):local.det=cv2.FaceDetectorYN.create(*self._detector_args)
        return local.det

    def preflight(self):
        image=np.zeros((320,320,3),np.uint8)
        workers=getattr(self,"workers",None)
        n=workers.workers if workers else 1
        if workers:workers.map(lambda _:self._det_for_worker().detect(image),range(n))
        else:self.det.detect(image)
        boxes=[[40,40,280,280] for _ in range(n)]
        p,s=workers.infer(self.model,image,boxes) if workers else self.model(image,boxes)
        if np.asarray(p).shape!=(n,106,2) or np.asarray(s).shape!=(n,106):
            raise RuntimeError(f"Unexpected face landmark output: {np.asarray(p).shape}, {np.asarray(s).shape}")

    def infer(self,frame,tracks,body_threshold,frame_index=None,person_first=False):
        start=time.perf_counter()
        workers=getattr(self,"workers",None)
        active_ids={t.id for t in tracks}
        # A very short previous spatial ROI is a detector search hint only,
        # not a face match or a carried-forward observation.
        if frame_index is not None and getattr(self,"hint_frames",0):
            self.hints={k:v for k,v in self.hints.items() if k in active_ids and frame_index-v[0]<=self.hint_frames}
        else:
            self.hints={}
        by_id={t.id:t for t in tracks}
        def find_candidate(t):
            data=head_roi(t,frame.shape,body_threshold)
            if data is None and t.id in self.hints:
                from .tracker import common_displacement
                _,old_box,old_body=self.hints[t.id]
                shift,reliable=common_displacement(old_body,t.detection,body_threshold)
                side=max(old_box[2]-old_box[0],old_box[3]-old_box[1])
                if reliable and np.linalg.norm(shift)<.65*side:
                    anchor=np.array([(old_box[0]+old_box[2])/2,(old_box[1]+old_box[3])/2])+shift
                    roi=clip_box((anchor[0]-side,anchor[1]-side,anchor[0]+side,anchor[1]+side),frame.shape[1],frame.shape[0])
                    if roi is not None:data=(roi,anchor)
            if data is None and person_first:data=person_box_head_roi(t,frame.shape)
            if data is None:return None
            roi,anchor=data
            x1,y1,x2,y2=roi
            crop=cv2.resize(frame[y1:y2,x1:x2],(320,320))
            _,rows=self._det_for_worker().detect(crop)
            if rows is None:return None
            options=[c for r in rows if (c:=candidate_from_yunet(r,roi,anchor,self.min_face_px,frame.shape)) is not None]
            if person_first:
                # Require a candidate inside the current person's detector box.
                b=t.detection.box
                xy=lambda c:((c[1][0]+c[1][2])/2,(c[1][1]+c[1][3])/2)
                options=[c for c in options if b[0]<=xy(c)[0]<=b[2] and b[1]<=xy(c)[1]<=b[3]]
            options.sort(key=lambda c:c[0])
            if not options or (len(options)>1 and options[1][0]-options[0][0]<.10):return None
            return options[0],t.id
        candidates=[c for c in (workers.map(find_candidate,tracks) if workers else map(find_candidate,tracks)) if c is not None]
        self.last_detection_ms=(time.perf_counter()-start)*1000
        landmark_start=time.perf_counter()
        result={};used=[];accepted=[]
        # Do not assign a single face to multiple overlapping body tracks.
        for (cost,box,p5,det_score),id_ in sorted(candidates,key=lambda c:c[0][0]):
            if any(box_iou(box,b)>.45 for b in used):continue
            accepted.append(((cost,box,p5,det_score),id_));used.append(box)
        if accepted and workers:
            p,s=workers.infer(self.model,frame,[list(c[0][1]) for c in accepted])
            if np.asarray(p).shape!=(len(accepted),106,2) or np.asarray(s).shape!=(len(accepted),106):
                raise RuntimeError("Unexpected face landmark shape")
        for i,((cost,box,p5,det_score),id_) in enumerate(accepted):
            if workers:pts,scores=np.asarray(p)[i],np.asarray(s)[i]
            else:
                pts,scores=self.model(frame,[list(box)])
                pts=np.asarray(pts)[0];scores=np.asarray(scores)[0]
            if pts.shape!=(106,2) or scores.shape!=(106,):
                raise RuntimeError("Unexpected face landmark shape")
            x1,y1,x2,y2=box; margin=.20*max(x2-x1,y2-y1)
            valid=(scores>=self.threshold)&np.isfinite(pts).all(axis=1)
            valid &= (pts[:,0]>=max(0,x1-margin))&(pts[:,0]<min(frame.shape[1],x2+margin))
            valid &= (pts[:,1]>=max(0,y1-margin))&(pts[:,1]<min(frame.shape[0],y2+margin))
            clean=np.where(valid,scores,0.)
            count=int(valid.sum())
            yaw,pitch,roll=estimate_angles(p5,frame.shape) if count>=40 else (None,None,None)
            result[id_]=FaceObservation(box,pts,clean,det_score,count,yaw,pitch,roll)
            if frame_index is not None and getattr(self,"hint_frames",0) and count>=20:
                self.hints[id_]=(frame_index,box,by_id[id_].detection)
        self.last_landmark_ms=(time.perf_counter()-landmark_start)*1000
        return result

def synthetic_faces(frame,tracks,idx,person_first=False,structured_geometry=False):
    """Synthetic-only geometry for HUD tests; never read a real face model."""
    out={}
    for t in tracks:
        if (idx//8)%3==1 and t.id==2:continue
        data=head_roi(t,frame.shape,.35)
        if data is None and person_first:data=person_box_head_roi(t,frame.shape)
        if data is None:continue
        _,anchor=data;cx,cy=anchor
        b=clip_box((cx-37,cy-38,cx+37,cy+42),frame.shape[1],frame.shape[0])
        if b is None:continue
        theta=np.linspace(0,2*np.pi,106,endpoint=False)
        pts=np.column_stack((cx+26*np.cos(theta),cy+31*np.sin(theta)))
        # Synthetic non-rigid deformation for testing the activity visualization.
        # These circles are NOT face measurements, predictions or expressions.
        mask=(theta>.15*np.pi)&(theta<.92*np.pi)
        pts[mask,1]+=4.5*np.sin(idx*.22+t.id*.8)
        if structured_geometry:
            from .facial_geometry import synthetic_layout
            pts=synthetic_layout(pts,cx,cy,idx,t.id)
        out[t.id]=FaceObservation(b,pts,np.ones(106),.99,106,8.,-4.,2.)
    return out
