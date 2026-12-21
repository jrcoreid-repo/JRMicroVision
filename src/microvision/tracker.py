"""Short-lived geometric association; no face matching or identity database."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment

@dataclass
class Detection:
    points: np.ndarray
    scores: np.ndarray
    box: np.ndarray
    confidence: float

@dataclass
class Track:
    id: int
    detection: Detection
    frame: int
    velocity: np.ndarray
    motion: float | None = None

def make_detection(points, scores, threshold=.35):
    points = np.asarray(points, dtype=float)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if points.ndim != 2 or points.shape[0] < 17 or points.shape[1] < 2:
        return None
    points = points[:, :2]
    if len(scores) != len(points):
        return None
    good = (scores[:17] >= threshold) & np.isfinite(points[:17]).all(axis=1)
    if good.sum() < 4:
        return None
    p = points[:17][good]
    lo, hi = p.min(0), p.max(0)
    extent = np.maximum(hi-lo, 10)
    box = np.r_[lo - .08*extent, hi + .08*extent]
    return Detection(points, scores, box, float(np.mean(scores[:17][good])))

def center(box):
    return (box[:2]+box[2:])/2

def area(box):
    return float(np.prod(np.maximum(box[2:]-box[:2],0)))

def iou(a,b):
    inter = np.r_[np.maximum(a[:2],b[:2]),np.minimum(a[2:],b[2:])]
    common = area(inter)
    return common / max(area(a)+area(b)-common, 1e-8)

def normalized_pose(d):
    # Relative to torso center and estimated body scale; not physical distance.
    p=d.points[:17]
    s=d.scores[:17]
    torso = [i for i in (5,6,11,12) if s[i]>=.35 and np.isfinite(p[i]).all()]
    origin=np.mean(p[torso],0) if len(torso)>=2 else center(d.box)
    return (p-origin)/max(d.box[3]-d.box[1], 20.)

def pose_distance(a,b, motion=False):
    valid=(a.scores[:17]>=.35)&(b.scores[:17]>=.35)
    # Exclude facial points: compare the body.
    valid[:5]=False
    pa,pb=normalized_pose(a),normalized_pose(b)
    valid &= np.isfinite(pa).all(1)&np.isfinite(pb).all(1)
    if valid.sum()<4:
        return None
    dist = np.linalg.norm(pa[valid]-pb[valid],axis=1)
    # Clipped mean retains localized gesture motion while limiting tracking outliers.
    return float(np.mean(np.minimum(dist,.5)) if motion else np.median(dist))

class Tracker:
    def __init__(self, max_missing=24, smooth=.35, max_cost=.91):
        self.max_missing=max_missing
        self.smooth=smooth
        self.max_cost=max_cost
        self.tracks={}
        self.next_id=1

    def update(self, detections, frame, fps):
        self.tracks={k:t for k,t in self.tracks.items() if frame-t.frame<=self.max_missing}
        tracks=list(self.tracks.values())
        cost=np.full((len(tracks),len(detections)), 1e6)
        for i,t in enumerate(tracks):
            dt=frame-t.frame
            shift=np.tile(t.velocity*min(dt,6),2)
            pred=t.detection.box+shift
            scale=max(pred[3]-pred[1],30)
            for j,d in enumerate(detections):
                dist=float(np.linalg.norm(center(pred)-center(d.box))/scale)
                overlap=iou(pred,d.box)
                pd=pose_distance(t.detection,d)
                if (dist<.65 or overlap>.1) and dist<1.2:
                    cost[i,j]=.50*(1-overlap)+.35*min(dist,1)+.15*min((pd if pd is not None else .2)*3,1)
        used=set()
        matched=[]
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if cost[i,j]>self.max_cost:
                    continue
                t,d=tracks[i],detections[j]
                dt=max(1,frame-t.frame)
                pd=pose_distance(t.detection,d,motion=True)
                motion=None
                if pd is not None and dt==1:
                    raw=pd*fps/dt
                    motion=raw if t.motion is None else (1-self.smooth)*t.motion+self.smooth*raw
                vel=(center(d.box)-center(t.detection.box))/dt
                t.velocity=.5*t.velocity+.5*vel
                t.detection=d
                t.frame=frame
                t.motion=motion
                used.add(j)
                matched.append(t)
        for j,d in enumerate(detections):
            if j not in used:
                t=Track(self.next_id,d,frame,np.zeros(2))
                self.tracks[t.id]=t
                self.next_id+=1
                matched.append(t)
        return sorted(matched,key=lambda t:t.id)
