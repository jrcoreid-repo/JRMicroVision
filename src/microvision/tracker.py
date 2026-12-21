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
    hits: int = 1
    consecutive_hits: int = 1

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


def common_displacement(a,b,threshold=.35):
    """Median displacement of corresponding visible torso joints. When torso
    evidence is sparse, use other common body points; never facial appearance."""
    n=min(len(a.points),len(b.points),17)
    pa,pb=a.points[:n],b.points[:n]
    valid=(a.scores[:n]>=threshold)&(b.scores[:n]>=threshold)
    valid &= np.isfinite(pa).all(axis=1)&np.isfinite(pb).all(axis=1)
    torso=[i for i in (5,6,11,12) if i<n and valid[i]]
    ids=torso if len(torso)>=2 else [i for i in range(5,n) if valid[i]]
    if len(ids)>=2:
        return np.median(pb[ids]-pa[ids],axis=0),True
    return center(b.box)-center(a.box),False


class StableTracker(Tracker):
    """Conservative short-term motion/torso association, without identity ReID.

    No observed track is emitted for an ambiguous or unobserved assignment.
    Lost tracks retain geometry only for a finite window. New IDs cannot
    overwrite a locked HUD slot. This is not a claim of person identity.
    """
    def __init__(self,max_missing=48,threshold=.35,smooth=.35):
        super().__init__(max_missing=max_missing,smooth=smooth,max_cost=.85)
        self.threshold=threshold
        self.ambiguous_detections=0

    def update(self,detections,frame,fps):
        self.tracks={k:t for k,t in self.tracks.items() if frame-t.frame<=self.max_missing}
        tracks=list(self.tracks.values())
        cost=np.full((len(tracks),len(detections)),1e6)
        for i,t in enumerate(tracks):
            dt=max(1,frame-t.frame)
            shift=t.velocity*min(dt,16)
            pred=t.detection.box+np.tile(shift,2)
            oldscale=max(t.detection.box[3]-t.detection.box[1],30.)
            for j,d in enumerate(detections):
                scale=max(oldscale,d.box[3]-d.box[1],30.)
                # Cheap coarse rejection before torso/joint comparisons in crowds.
                if np.linalg.norm(center(d.box)-center(pred))>1.5*scale:continue
                displacement,reliable=common_displacement(t.detection,d,self.threshold)
                dist=float(np.linalg.norm(displacement-shift))/scale
                ov=iou(pred,d.box)
                # Conservative gate; if only bbox center is available, require
                # overlap or close proximity. An old track pays an age penalty.
                gate=.49 if reliable else .30
                gate+=min(.13,max(0,dt-1)*.008)
                if dist>gate and not (ov>.35 and dist<.72):continue
                pd=pose_distance(t.detection,d)
                shape_pen=min((pd if pd is not None else .18)*2.0,1.)
                age_pen=min(.13,max(0,dt-1)*.007)
                cost[i,j]=.64*min(dist,1)+.21*(1-ov)+.15*shape_pen+age_pen
        used=set();ambiguous=set();matched=[]
        self.ambiguous_detections=0
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                value=cost[i,j]
                if value>self.max_cost:continue
                t,d=tracks[i],detections[j]
                # Near-tied alternatives during overlap/occlusion: abstain.
                # Do not create a new ID for that ambiguous detection either.
                rival_rows=[k for k in range(len(tracks)) if k!=i and
                    cost[k,j]<self.max_cost and abs(cost[k,j]-value)<.045]
                rival_cols=[k for k in range(len(detections)) if k!=j and
                    cost[i,k]<self.max_cost and abs(cost[i,k]-value)<.055 and
                    iou(d.box,detections[k].box)>.20]
                if rival_rows or rival_cols:
                    ambiguous.add(j)
                    ambiguous.update(rival_cols)
                    continue
                used.add(j)
                dt=max(1,frame-t.frame)
                pd=pose_distance(t.detection,d,motion=True)
                motion=None
                if dt==1 and pd is not None:
                    raw=pd*fps
                    motion=raw if t.motion is None else .65*t.motion+.35*raw
                delta,_=common_displacement(t.detection,d,self.threshold)
                vel=delta/dt
                scale=max(d.box[3]-d.box[1],30.)
                speed=float(np.linalg.norm(vel))
                if speed>.22*scale:vel*=.22*scale/speed
                t.velocity=.40*t.velocity+.60*vel
                t.detection=d;t.frame=frame;t.motion=motion
                t.hits+=1;t.consecutive_hits=t.consecutive_hits+1 if dt==1 else 1
                matched.append(t)
        self.ambiguous_detections=len(ambiguous-used)
        for j,d in enumerate(detections):
            if j in used or j in ambiguous:continue
            # Avoid a new ID when a plausible existing match was not selected.
            # This matters when one person produces duplicate/partial poses.
            if any(cost[i,j]<.50 and iou(tracks[i].detection.box,d.box)>.50
                   for i in range(len(tracks))):
                continue
            t=Track(self.next_id,d,frame,np.zeros(2))
            self.tracks[t.id]=t;self.next_id+=1
            matched.append(t)
        return sorted(matched,key=lambda t:t.id)
