"""Observable short-window facial landmark deformation, NOT emotion inference.

A 2D similarity transform removes translation, uniform scale and image-plane
roll. Residual geometry can still include viewpoint, jitter, and articulation.
No face embeddings, emotional state labels, student scores or identity matching.
"""
from collections import deque
import math
import numpy as np

BAR_MAX_PCT=5.0
WINDOW_S=.20
MIN_FACE_PX=36
MIN_COMMON=60

def _fit(old,new):
    a=old-old.mean(axis=0);b=new-new.mean(axis=0)
    denom=float(np.sum(a*a))
    if denom<1e-6:return None
    u,_,vt=np.linalg.svd(a.T@b)
    rot=u@vt
    if np.linalg.det(rot)<0:
        u[:,-1]*=-1
        rot=u@vt
    scale=float(np.sum((a@rot)*b))/denom
    if not math.isfinite(scale) or scale<=0:return None
    return rot,scale,new.mean(axis=0)-old.mean(axis=0)@rot*scale

def deformation_percent(older,current):
    """80th percentile landmark displacement after robust global alignment,
    as percent of current face-box width. None denotes insufficient evidence."""
    p,q=np.asarray(older.points,float),np.asarray(current.points,float)
    if p.shape!=(106,2) or q.shape!=(106,2):return None
    valid=(older.scores>0)&(current.scores>0)&np.isfinite(p).all(axis=1)&np.isfinite(q).all(axis=1)
    if int(valid.sum())<MIN_COMMON:return None
    p,q=p[valid],q[valid]
    try:
        fit=_fit(p,q)
        if fit is None:return None
        r,s,t=fit
        resid=np.linalg.norm(p@r*s+t-q,axis=1)
        inlier=resid<=np.percentile(resid,85)
        if inlier.sum()>=40:
            fit=_fit(p[inlier],q[inlier])
            if fit is not None:r,s,t=fit
        resid=np.linalg.norm(p@r*s+t-q,axis=1)
    except (ValueError,np.linalg.LinAlgError):
        return None
    width=current.box[2]-current.box[0]
    if width<MIN_FACE_PX:return None
    return float(100*np.percentile(resid,80)/width)

def quality(f):
    if f is None:return "NO FACE"
    if min(f.box[2]-f.box[0],f.box[3]-f.box[1])<MIN_FACE_PX:return "FACE TOO SMALL"
    if f.count<MIN_COMMON:return "LOW LANDMARKS"
    if (f.yaw is None or f.pitch is None or f.roll is None or
        not all(math.isfinite(a) for a in (f.yaw,f.pitch,f.roll))):return "ANGLE N/A"
    if abs(f.yaw)>35 or abs(f.pitch)>30:return "HEAD TURN"
    return None

class FacialActivity:
    """One short history per visible slot; no index carried across missing faces."""
    def __init__(self,fps):
        self.lag=max(1,round(fps*WINDOW_S))
        self.window_s=self.lag/fps
        self.history={}
        self.recent={}
        self.values={}
        self.reasons={}

    def update(self,frame,faces,slots):
        ids={i for i in slots if i is not None}
        self.history={k:v for k,v in self.history.items() if k in ids}
        self.recent={k:v for k,v in self.recent.items() if k in ids}
        self.values={};self.reasons={}
        for id_ in ids:
            f=faces.get(id_)
            reason=quality(f)
            if reason:
                self.history.pop(id_,None);self.recent.pop(id_,None)
                self.reasons[id_]=reason
                continue
            hist=self.history.setdefault(id_,deque(maxlen=self.lag+1))
            if hist and hist[-1][0]!=frame-1:
                hist.clear();self.recent.pop(id_,None)
            # Keep only this short, anonymous in-memory measurement window.
            hist.append((frame,f))
            if len(hist)<self.lag+1:
                self.reasons[id_]="ACQUIRING"
                continue
            earlier=hist[0][1]
            # Do not turn simultaneous large 3D head changes into facial activity.
            yaw=[v.yaw for _,v in hist];pitch=[v.pitch for _,v in hist]
            if max(yaw)-min(yaw)>10 or max(pitch)-min(pitch)>10:
                self.reasons[id_]="HEAD MOTION"
                self.recent.pop(id_,None)
                continue
            result=deformation_percent(earlier,f)
            if result is None or not math.isfinite(result):
                self.reasons[id_]="LOW QUALITY"
                self.recent.pop(id_,None)
                continue
            # Median of up to 3 consecutive valid results damps detector jitter.
            recent=self.recent.setdefault(id_,deque(maxlen=3))
            recent.append(result)
            self.values[id_]=float(np.median(recent))
            self.reasons[id_]="OBSERVED"
        return self.values
