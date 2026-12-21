"""Person-box-first short-lived tracking; no biometric or appearance ReID."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from .tracker import Track,Detection,make_detection,center,area,iou,pose_distance

@dataclass
class BoxDetection:
    box: np.ndarray
    confidence: float | None = None  # genuine detector score, when supplied

@dataclass
class BoxTrack:
    id: int
    detection: BoxDetection
    frame: int
    velocity: np.ndarray
    hits: int=1
    consecutive_hits: int=1

def valid_boxes(raw,shape):
    h,w=shape[:2]
    if raw is None:return []
    a=np.asarray(raw,float)
    if a.size==0:return []
    if a.ndim!=2 or a.shape[1]<4:raise ValueError(f"Unexpected person boxes: {a.shape}")
    out=[]
    for row in a:
        b=row[:4].copy()
        if not np.isfinite(b).all():continue
        b[::2]=np.clip(b[::2],0,w);b[1::2]=np.clip(b[1::2],0,h)
        if b[2]-b[0]<12 or b[3]-b[1]<20:continue
        score=float(row[4]) if len(row)>4 else None
        if score is not None and (not np.isfinite(score) or not 0<=score<=1):continue
        out.append(BoxDetection(b,score))
    return out

def decode_yolox_scores(output,input_size,ratio,threshold=.40,nms_threshold=.45):
    """Decode the pinned RTMLib HumanArt YOLOX output, retaining actual scores.

    Nx5 is exported with embedded NMS: xyxy, confidence. Raw Nx6+ uses
    objectness * person class score and a stride-8/16/32 YOLOX grid.
    Unknown shapes fail explicitly, rather than inventing confidence.
    """
    a=np.asarray(output)
    if a.ndim!=3 or a.shape[0]!=1 or a.shape[2]<5:
        raise RuntimeError(f"Unsupported YOLOX output: {a.shape}")
    if not np.isfinite(ratio) or ratio<=0:raise ValueError("Invalid resize ratio")
    data=a[0]
    if data.shape[1]==5:
        boxes=data[:,:4]/ratio
        scores=data[:,4]
        raw=False
    else:
        h,w=input_size
        cells=[];strides=[]
        for stride in (8,16,32):
            yy,xx=np.indices((h//stride,w//stride))
            grid=np.stack((xx.ravel(),yy.ravel()),axis=1)
            cells.append(grid);strides.append(np.full((len(grid),1),stride))
        grid=np.concatenate(cells);stride=np.concatenate(strides)
        if len(data)!=len(grid):raise RuntimeError(f"YOLOX raw grid mismatch: {a.shape}")
        scores=data[:,4]*data[:,5]  # HumanArt person class (first class)
        xy=(data[:,:2]+grid)*stride
        with np.errstate(over="ignore",invalid="ignore"):
            wh=np.exp(data[:,2:4])*stride
        boxes=np.concatenate((xy-wh/2,xy+wh/2),axis=1)/ratio
        raw=True
    keep=np.isfinite(boxes).all(1)&np.isfinite(scores)&(scores>=threshold)&(scores<=1)
    keep&=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    boxes=boxes[keep];scores=scores[keep]
    if raw and len(boxes):
        # Standalone single-class NMS avoids importing model runtime in tests.
        order=np.argsort(-scores,kind="stable");chosen=[]
        sizes=np.prod(boxes[:,2:]-boxes[:,:2],axis=1)
        while len(order):
            i=order[0];chosen.append(i)
            other=order[1:]
            overlap=np.maximum(0,np.minimum(boxes[i,2:],boxes[other,2:])-np.maximum(boxes[i,:2],boxes[other,:2]))
            inter=np.prod(overlap,axis=1)
            union=sizes[i]+sizes[other]-inter
            order=other[inter/np.maximum(union,1e-8)<=nms_threshold]
        boxes=boxes[chosen];scores=scores[chosen]
    return np.column_stack((boxes,scores))

class PersonBoxTracker:
    """Motion + overlap association on detector boxes, independent of pose.
    Reject ambiguous overlapping assignments instead of claiming identity.
    """
    def __init__(self,max_missing=48):
        self.max_missing=max_missing;self.tracks={};self.next_id=1
        self.ambiguous_detections=0

    def update(self,detections,frame,fps):
        self.tracks={k:t for k,t in self.tracks.items() if frame-t.frame<=self.max_missing}
        tracks=list(self.tracks.values())
        cost=np.full((len(tracks),len(detections)),1e6)
        for i,t in enumerate(tracks):
            dt=max(1,frame-t.frame)
            prev=t.detection.box
            pred=prev+np.tile(t.velocity*min(dt,15),2)
            for j,d in enumerate(detections):
                b=d.box;scale=max(prev[3]-prev[1],b[3]-b[1],30.)
                dist=float(np.linalg.norm(center(pred)-center(b)))/scale
                ov=iou(pred,b)
                ar=min(area(b),area(prev))/max(area(b),area(prev),1.)
                if (dist>.30+min(.17,.008*(dt-1)) and ov<.12) or ar<.20:continue
                cost[i,j]=.53*(1-ov)+.32*min(dist,1)+.15*(1-ar)+min(.13,.008*(dt-1))
        used=set();ambiguous=set();matched=[]
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                value=cost[i,j]
                if value>.85:continue
                t=tracks[i];d=detections[j]
                rival=[k for k in range(len(tracks)) if k!=i and cost[k,j]<.85 and abs(cost[k,j]-value)<.045]
                choices=[k for k in range(len(detections)) if k!=j and cost[i,k]<.85 and
                         abs(cost[i,k]-value)<.055 and iou(d.box,detections[k].box)>.20]
                if rival or choices:
                    ambiguous.add(j);ambiguous.update(choices);continue
                dt=max(1,frame-t.frame)
                vel=(center(d.box)-center(t.detection.box))/dt
                limit=.22*max(d.box[3]-d.box[1],30.)
                speed=float(np.linalg.norm(vel))
                if speed>limit:vel*=limit/speed
                t.velocity=.4*t.velocity+.6*vel
                t.detection=d;t.frame=frame;t.hits+=1
                t.consecutive_hits=t.consecutive_hits+1 if dt==1 else 1
                used.add(j);matched.append(t)
        self.ambiguous_detections=len(ambiguous-used)
        for j,d in enumerate(detections):
            if j in used or j in ambiguous:continue
            if any(cost[i,j]<.48 and iou(t.detection.box,d.box)>.50 for i,t in enumerate(tracks)):continue
            t=BoxTrack(self.next_id,d,frame,np.zeros(2))
            self.tracks[t.id]=t;self.next_id+=1;matched.append(t)
        return sorted(matched,key=lambda t:t.id)

class ConfidenceCascadeTracker:
    """Conservative, local box-only association (not an upstream ByteTrack port).

    A strong detection may start a track; a weaker detection may only update
    a recent, geometrically unambiguous existing track. Never recognize a
    person across clips, use appearance embeddings, or emit predictions as
    observations. Prolonged ambiguous overlap ends the affected trajectory.
    """
    def __init__(self,max_missing=48,high_conf=.40,low_conf=.15):
        if not 0<=low_conf<=high_conf<=1:raise ValueError("Invalid confidence cascade")
        self.max_missing=max_missing
        self.high_conf=high_conf;self.low_conf=low_conf
        self.tracks={};self.next_id=1
        self.conflicts={}
        self.uncertain_ids=set()
        self.status={}
        self.ambiguous_detections=0
        self.events={}
        self.totals={k:0 for k in ("high_matches","weak_matches","recovered_after_gap","new_tracks","expired_tracks","retired_ambiguous")}

    def _cost(self,tracks,detections,frame,fps):
        """Vectorized motion/overlap on the original detector boxes."""
        if not tracks or not detections:return np.full((len(tracks),len(detections)),np.inf)
        prev=np.asarray([t.detection.box for t in tracks],float)
        boxes=np.asarray([d.box for d in detections],float)
        dt=np.asarray([max(1,frame-t.frame) for t in tracks])
        gap=np.maximum(0,dt-1)/fps
        # Bound prediction to 0.25s: older uncertain paths are not extrapolated
        # indefinitely into neighboring subjects.
        shift=np.asarray([t.velocity for t in tracks])*np.minimum(dt,max(1,.25*fps))[:,None]
        pred=prev+np.tile(shift,(1,2))
        pc=(pred[:,:2]+pred[:,2:])/2;bc=(boxes[:,:2]+boxes[:,2:])/2
        ps=prev[:,2:]-prev[:,:2];bs=boxes[:,2:]-boxes[:,:2]
        size=np.maximum(np.maximum(ps[:,None,:],bs[None,:,:]),20.)
        dist=np.linalg.norm((pc[:,None,:]-bc[None,:,:])/size,axis=2)
        overlap=np.maximum(0,np.minimum(pred[:,None,2:],boxes[None,:,2:])-np.maximum(pred[:,None,:2],boxes[None,:,:2]))
        inter=overlap.prod(axis=2)
        pa=ps.prod(1)[:,None];ba=bs.prod(1)[None,:]
        ious=inter/np.maximum(pa+ba-inter,1e-8)
        ratio=np.minimum(pa,ba)/np.maximum(np.maximum(pa,ba),1.)
        cost=.55*(1-ious)+.30*dist+.15*(1-ratio)+np.minimum(.12,.18*gap[:,None])
        # Tighten spatial requirements with a gap, rather than allowing a
        # missing track to jump anywhere in the vicinity.
        gate=((ious>=.12)|(dist<=.25)) & (dist<=.52) & (ratio>=.28)
        gate &= (gap[:,None]<=.25)|((ious>=.28)&(dist<=.32))
        cost[~gate|(cost>.78)]=np.inf
        return cost

    def update(self,detections,frame,fps):
        fps=max(float(fps),1.)
        self.events={k:0 for k in self.totals}
        self.status={id(d):"below_threshold" for d in detections}
        self.uncertain_ids=set()
        for k,t in list(self.tracks.items()):
            if frame-t.frame>self.max_missing:
                del self.tracks[k];self.conflicts.pop(k,None);self.events["expired_tracks"]+=1
        for k,start in list(self.conflicts.items()):
            if frame-start>=max(1,round(.35*fps)):
                self.tracks.pop(k,None);self.conflicts.pop(k,None)
                self.uncertain_ids.add(k);self.events["retired_ambiguous"]+=1
        tracks=list(self.tracks.values())
        # A missing confidence does not silently become a valid high score.
        high=[j for j,d in enumerate(detections) if d.confidence is not None and d.confidence>=self.high_conf]
        low=[j for j,d in enumerate(detections) if d.confidence is not None and self.low_conf<=d.confidence<self.high_conf]
        cost=self._cost(tracks,detections,frame,fps)
        used=set();matched_rows=set();blocked_rows=set();blocked_cols=set()
        matched=[]
        # Reject a possible merged box that encloses two predicted centers
        # and is substantially larger than either underlying observation.
        if tracks and high:
            boxes=np.asarray([t.detection.box for t in tracks])
            dt=np.minimum([max(1,frame-t.frame) for t in tracks],max(1,.25*fps))
            centers=(boxes[:,:2]+boxes[:,2:])/2+np.asarray([t.velocity for t in tracks])*dt[:,None]
            sizes=(boxes[:,2:]-boxes[:,:2]).prod(1)
            for j in high:  # weak proposals must not veto strong observations
                b=detections[j].box
                enclosed=np.flatnonzero(np.all((centers>=b[:2])&(centers<=b[2:]),axis=1)&(area(b)>=1.35*sizes))
                if len(enclosed)>1:
                    blocked_rows.update(enclosed.tolist());blocked_cols.add(j)
        def mark_conflict(i,j,others_i,others_j):
            blocked_rows.update([i,*others_i]);blocked_cols.update([j,*others_j])
        def stage(cols,weak=False):
            rows=[i for i,t in enumerate(tracks) if i not in matched_rows and i not in blocked_rows
                  and (not weak or (t.hits>=2 and frame-t.frame<=max(1,round(.20*fps))))]
            cols=[j for j in cols if j not in used and j not in blocked_cols]
            if not rows or not cols:return
            sub=cost[np.ix_(rows,cols)].copy()
            if weak:
                sub[sub>.44]=np.inf
                # Weak observations also must not compete with a stronger
                # candidate that already belongs to another path.
                for ii,i in enumerate(rows):
                    if any(np.isfinite(cost[i,j]) for j in high):sub[ii,:]=np.inf
            # Compute conflict groups before accepting any pair. This avoids
            # half-updating a crossing when a later assignment is ambiguous.
            margin=.09 if not weak else .12
            row_best=np.min(sub,axis=1)
            col_best=np.min(sub,axis=0)
            for ii,jj in np.argwhere(np.isfinite(sub)&(sub<=row_best[:,None]+1e-8)&(sub<=col_best[None,:]+1e-8)):
                i,j=rows[ii],cols[jj];v=sub[ii,jj]
                ri=[rows[k] for k in np.flatnonzero(sub[:,jj]<=v+margin) if k!=ii]
                cj=[cols[k] for k in np.flatnonzero(sub[ii,:]<=v+margin) if k!=jj]
                if ri or cj:mark_conflict(i,j,ri,cj)
            for ii,i in enumerate(rows):
                if i in blocked_rows:continue
                jj=int(np.argmin(sub[ii,:]));j=cols[jj];v=sub[ii,jj]
                if j in blocked_cols or not np.isfinite(v) or v>np.min(sub[:,jj])+1e-8:continue
                # A low-score box must also be unique against *all* existing
                # paths, including those updated by a strong observation.
                if weak and any(k!=i and np.isfinite(cost[k,j]) and cost[k,j]<=v+margin for k in range(len(tracks))):
                    blocked_cols.add(j);continue
                t=tracks[i];d=detections[j];dt=max(1,frame-t.frame)
                vel=(center(d.box)-center(t.detection.box))/dt
                limit=2.5*max(d.box[3]-d.box[1],30.)/fps
                speed=float(np.linalg.norm(vel))
                if speed>limit:vel*=limit/speed
                alpha=1.-math.exp(-dt/(.10*fps))
                t.velocity=(1-alpha)*t.velocity+alpha*vel
                t.detection=d;t.frame=frame;t.hits+=1
                t.consecutive_hits=t.consecutive_hits+1 if dt==1 else 1
                self.conflicts.pop(t.id,None)
                used.add(j);matched_rows.add(i);matched.append(t)
                tag="weak_match" if weak else "high_match"
                self.status[id(d)]=tag
                self.events["weak_matches" if weak else "high_matches"]+=1
                if dt>1:self.events["recovered_after_gap"]+=1
        stage(high)
        stage(low,True)
        # Preserve the old slot as missing during ambiguity; never emit a
        # fabricated box, pose, or facial measurement. Retire after a bounded
        # ambiguous interval (including following missed frames).
        for i in blocked_rows-matched_rows:
            self.conflicts.setdefault(tracks[i].id,frame)
        for k,start in list(self.conflicts.items()):
            self.uncertain_ids.add(k)
        for j in high+low:
            if j in used:continue
            d=detections[j]
            if j in blocked_cols:
                self.status[id(d)]="ambiguous"
            elif np.isfinite(cost[:,j]).any():
                self.status[id(d)]="association_rejected"
            elif j in low:
                self.status[id(d)]="weak_unmatched"
            else:
                t=BoxTrack(self.next_id,d,frame,np.zeros(2))
                self.tracks[t.id]=t;self.next_id+=1;matched.append(t)
                self.status[id(d)]="new_track";self.events["new_tracks"]+=1
        self.ambiguous_detections=sum(v=="ambiguous" for v in self.status.values())
        for k,v in self.events.items():self.totals[k]+=v
        return sorted(matched,key=lambda t:t.id)


class PersonPoseAssembler:
    """Map independently estimated pose to the existing person-track ID.
    Preserve box IDs when pose is unavailable; no pose measurements invented.
    """
    def __init__(self,threshold=.35):
        self.threshold=threshold;self.previous={}

    def assemble(self,frame,fps,selected,predictions):
        ids={t.id for t in selected}
        self.previous={k:v for k,v in self.previous.items() if k in ids and v.frame==frame-1}
        observed=[];analysis=[]
        for person in selected:
            d=predictions.get(person.id)
            b=person.detection.box.copy()
            if d is None:
                # Used only as a geometric face-search candidate; never counted as pose.
                d=Detection(np.full((17,2),np.nan),np.zeros(17),b,0.)
                analysis.append(Track(person.id,d,frame,person.velocity.copy()))
                self.previous.pop(person.id,None)
                continue
            # Full detector box is the tracking/crop box, not a landmark extent.
            d=Detection(d.points.copy(),d.scores.copy(),b,d.confidence)
            motion=None
            prev=self.previous.get(person.id)
            if prev is not None:
                dist=pose_distance(prev.detection,d,motion=True)
                if dist is not None:
                    raw=dist*fps
                    motion=raw if prev.motion is None else .65*prev.motion+.35*raw
            t=Track(person.id,d,frame,person.velocity.copy(),motion)
            self.previous[person.id]=t
            observed.append(t);analysis.append(t)
        return observed,analysis

def filter_pose(points,scores,box,threshold):
    """Reject points projected far outside the tracked person's crop."""
    p=np.asarray(points,float);s=np.asarray(scores,float).copy()
    if p.shape!=(17,2) or s.shape!=(17,):return None
    x1,y1,x2,y2=box;mx=.12*(x2-x1);my=.12*(y2-y1)
    valid=(p[:,0]>=x1-mx)&(p[:,0]<=x2+mx)&(p[:,1]>=y1-my)&(p[:,1]<=y2+my)&np.isfinite(p).all(axis=1)
    s[~valid]=0.
    return make_detection(p,s,threshold)

class PersonFirstBackend:
    """Reuse pinned RTMLib YOLOX/RTMPose sessions, split detector from pose."""
    def __init__(self,device,quality,threshold,person_threshold=.40,workers=None):
        from .backend import PoseBackend
        self._backend=PoseBackend(device,"rtmpose",quality,threshold)
        self.detector=self._backend.engine.det_model
        self.pose_model=self._backend.engine.pose_model
        self.providers=self._backend.providers
        self.threshold=threshold
        self.person_threshold=person_threshold
        self.workers=workers

    def detect(self,frame):
        image,ratio=self.detector.preprocess(frame)
        outputs=self.detector.inference(image)
        if not len(outputs):raise RuntimeError("Missing YOLOX detection output; check pinned model/runtime")
        rows=decode_yolox_scores(outputs[0],self.detector.model_input_size,ratio,self.person_threshold,self.detector.nms_thr)
        return valid_boxes(rows,frame.shape)

    def pose(self,frame,selected):
        if not selected:return {}  # RTMLib would otherwise run on the entire frame!
        boxes=[t.detection.box.tolist() for t in selected]
        workers=getattr(self,"workers",None)
        points,scores=workers.infer(self.pose_model,frame,boxes) if workers else self.pose_model(frame,bboxes=boxes)
        p,s=np.asarray(points),np.asarray(scores)
        if p.shape!=(len(selected),17,2) or s.shape!=(len(selected),17):
            raise RuntimeError(f"Unexpected selected pose output: {p.shape}, {s.shape}")
        return {t.id:filter_pose(p[i],s[i],t.detection.box,self.threshold) for i,t in enumerate(selected)}

    def preflight(self,frame):
        # Blank-pixel shape/provider preflight; no actual training footage needed.
        self.detect(frame)
        h,w=frame.shape[:2]
        b=BoxTrack(1,BoxDetection(np.array([w*.3,h*.2,w*.7,h*.8])),0,np.zeros(2))
        n=getattr(getattr(self,"workers",None),"workers",1)
        selected=[BoxTrack(i+1,b.detection,0,np.zeros(2)) for i in range(n)]
        self.pose(frame,selected)

def synthetic_people(frame,idx,fps,dropouts):
    from .cli import synthetic_detections
    h,w=frame.shape[:2];base=synthetic_detections(frame,idx,fps)[0].points
    people=[];sec=idx/fps
    for j in range(6):
        if dropouts and j==1 and .95<=sec<1.1:continue  # actual person-box dropout
        factor=.82 if j<4 else .36
        x=w*(.125+.25*j) if j<4 else w*(.36+.29*(j-4))
        y=h*.49 if j<4 else h*.22
        p=(base-base.mean(axis=0))*factor+np.array([x,y])
        d=make_detection(p,np.ones(17))
        score=.22 if dropouts and j==0 and 1.1<=sec<1.4 else .78+.03*j
        b=BoxDetection(d.box.copy(),score)
        pose=None if dropouts and ((j==1 and .45<=sec<.8) or 1.25<=sec<1.5) else d
        people.append((b,pose))
    return people

def synthetic_selected_poses(selected,people):
    return {t.id:max(people,key=lambda v:iou(t.detection.box,v[0].box))[1] for t in selected} if people else {}
