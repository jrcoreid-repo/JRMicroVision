"""Short-lived anonymous geometric face tracks and visible facial dynamics.

Only in-memory, session-local bounding-box associations. No face identity,
emotion, engagement, attention or clinical inference.
"""
from collections import deque
from dataclasses import dataclass,field
import math
import numpy as np

# Selected visible eyelid, brow and lip landmarks; eye corners define a
# 2D translation/scale/roll-normalized coordinate system. Perspective,
# out-of-plane head motion, occlusion and landmark noise still affect it.
FEATURES=(159,145,160,158,144,153,386,374,385,387,373,380,
          70,63,105,66,107,336,296,334,293,300,
          13,14,61,291,37,267,84,314,0,17)
ANCHORS=(33,263)
TTL_NS=450_000_000
MOTION_GAP_NS=250_000_000
HISTORY_NS=10_000_000_000
SAMPLE_NS=200_000_000
MAX_TRACKS=256


def normalized_features(face,w,h):
    if face.get("mesh_status")!="ok":
        return None
    mesh=face.get("mesh")
    if mesh is None or len(mesh)!=468:
        return None
    pts=np.asarray([mesh[i][:2] for i in (*ANCHORS,*FEATURES)],dtype=np.float64)
    if pts.shape!=(2+len(FEATURES),2) or not np.isfinite(pts).all() or (pts<0).any() or (pts>1).any():
        return None
    pts*=np.array([w,h],dtype=float)
    a,b=pts[:2]
    x=b-a
    distance=float(np.linalg.norm(x))
    if distance<2:
        return None
    unit=x/distance
    local=pts[2:]-(a+b)/2
    # Project onto perpendicular axes; divide by source-pixel eye distance.
    return np.column_stack((local@unit,local@np.array([-unit[1],unit[0]])))/distance


def percent(value):
    if isinstance(value,(float,int)) and math.isfinite(value) and value>=0:
        return round(value*100,2)
    return None


def geometry_values(face):
    if face.get("mesh_status")!="ok":
        return None,None
    g=face.get("geometry") or {}
    eyes=[percent(g.get(k)) for k in ("eye_opening_a","eye_opening_b")]
    eye=round(sum(eyes)/2,2) if all(v is not None for v in eyes) else None
    return eye,percent(g.get("mouth_opening"))


def association_scores(old,new):
    """Vectorized, conservative IoU/centroid matching in normalized image space."""
    a=np.asarray(old,dtype=float).reshape(-1,4)
    b=np.asarray(new,dtype=float).reshape(-1,4)
    if not len(a) or not len(b):
        return np.empty((len(a),len(b)))
    asz=np.maximum(1e-9,a[:,2:]-a[:,:2])
    bsz=np.maximum(1e-9,b[:,2:]-b[:,:2])
    area_a=np.prod(asz,axis=1)
    area_b=np.prod(bsz,axis=1)
    inter=np.prod(np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-
                                    np.maximum(a[:,None,:2],b[None,:,:2])),axis=2)
    iou=inter/np.maximum(area_a[:,None]+area_b[None,:]-inter,1e-9)
    ca=(a[:,:2]+a[:,2:])/2
    cb=(b[:,:2]+b[:,2:])/2
    diag=(np.linalg.norm(asz,axis=1)[:,None]+np.linalg.norm(bsz,axis=1)[None,:])/2
    dist=np.linalg.norm(ca[:,None,:]-cb[None,:,:],axis=2)/np.maximum(diag,1e-9)
    scale=area_b[None,:]/np.maximum(area_a[:,None],1e-9)
    allowed=(iou>=.20)&(dist<=.6)&(scale>=.25)&(scale<=4)
    return np.where(allowed,iou-.1*dist,-np.inf)


def unambiguous_matches(scores,margin=.10):
    if not scores.size:
        return {}
    row_best=np.argmax(scores,axis=1)
    col_best=np.argmax(scores,axis=0)
    result={}
    for j,i in enumerate(col_best):
        best=scores[i,j]
        if not np.isfinite(best) or row_best[i]!=j:
            continue
        row_alt=np.max(np.delete(scores[i],j)) if scores.shape[1]>1 else -np.inf
        col_alt=np.max(np.delete(scores[:,j],i)) if scores.shape[0]>1 else -np.inf
        if best-max(row_alt,col_alt)>=margin:
            result[j]=int(i)
    return result


@dataclass
class Track:
    ident:int
    box:list
    seen_ns:int
    previous_shape:object=None
    previous_shape_ns:int=0
    history:deque=field(default_factory=lambda:deque(maxlen=64))
    missing:bool=False

    def prune(self,ts):
        while self.history and ts-self.history[0][0]>HISTORY_NS:
            self.history.popleft()

    def mark_missing(self,ts):
        self.previous_shape=None
        self.previous_shape_ns=0
        if not self.missing:
            self.history.append((ts,None,None,None))
        self.missing=True
        self.prune(ts)

    def observe(self,face,ts,w,h):
        self.box=list(face["box"])
        self.seen_ns=ts
        self.missing=False
        shape=normalized_features(face,w,h)
        eye,mouth=geometry_values(face)
        motion=None
        if shape is not None and self.previous_shape is not None:
            dt=ts-self.previous_shape_ns
            if 0<dt<=MOTION_GAP_NS:
                motion=round(float(np.mean(np.linalg.norm(shape-self.previous_shape,axis=1)))*100/(dt/1e9),2)
        self.previous_shape=shape
        self.previous_shape_ns=ts if shape is not None else 0
        # Include gaps immediately when measurement validity changes, not only
        # when the 5 Hz chart sampling clock fires.
        gap=motion is None and self.history and self.history[-1][1] is not None
        if not self.history or ts-self.history[-1][0]>=SAMPLE_NS or gap:
            self.history.append((ts,motion,eye,mouth))
        self.prune(ts)
        return dict(motion_pct_eye_distance_s=motion,eye_opening_pct=eye,
                    mouth_opening_pct=mouth,
                    history=[[round((ts-t)/1e6),m,e,mo] for t,m,e,mo in self.history])


class FaceTracker:
    """Session-local association, retire ambiguous tracks instead of guessing.

    IDs are only temporary box tracks, not biometric identifiers. Crossings,
    occlusion, low recall and similar overlap can still cause resets/swaps.
    """
    def __init__(self,w,h):
        self.w,self.h=w,h
        self.tracks={}
        self.next_id=1
        self.last_ts=None

    def update(self,faces,ts):
        if self.last_ts is not None and ts<=self.last_ts:
            self.tracks.clear()
        self.last_ts=ts
        self.tracks={k:v for k,v in self.tracks.items() if 0<=ts-v.seen_ns<=TTL_NS}
        old=list(self.tracks.values())
        scores=association_scores([t.box for t in old],[f["box"] for f in faces])
        matches=unambiguous_matches(scores)
        used=set(matches.values())
        for i,t in enumerate(old):
            if i not in used:
                if scores.shape[1] and np.isfinite(scores[i]).any():
                    # Competition/ambiguity: terminate rather than attach an old
                    # history to a possibly different current observation.
                    self.tracks.pop(t.ident,None)
                else:
                    t.mark_missing(ts)
        for j,f in enumerate(faces):
            if j in matches:
                t=old[matches[j]]
            else:
                t=Track(self.next_id,list(f["box"]),ts)
                self.next_id+=1
                self.tracks[t.ident]=t
            f["track_id"]=t.ident
            f["activity"]=t.observe(f,ts,self.w,self.h)
        # Current detections are bounded by the decoder; evict dormant entries
        # first if many transient boxes appear, keeping RAM use bounded.
        if len(self.tracks)>MAX_TRACKS:
            dormant=sorted((t for t in self.tracks.values() if t.missing),key=lambda t:t.seen_ns)
            for t in dormant[:len(self.tracks)-MAX_TRACKS]:
                self.tracks.pop(t.ident,None)
        return faces
