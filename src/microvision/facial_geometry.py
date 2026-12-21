"""Visible, image-plane facial geometry; not FACS coding or emotion inference.

RTMPose Face6 uses the LaPa 106-point topology. The landmark correspondence
is documented by MMPose's LaPa-to-COCO-WholeBody mapping:
https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py
Lengths are expressed as percent of observed inter-eye-center distance.
Brow changes use a short first valid reference, NOT assumed neutral.
"""
from collections import deque
import math
import numpy as np

# Mapped eyes, central brow and inner brow, outer and inner lips (zero-based).
EYES=((66,70),(75,79))
BROWS=(35,44,37,42)
MOUTH=(84,90,98,102)
METRICS=("lip_lift","mouth_gap","brow_up_delta","brow_in_delta")
# For visual bar scaling only, never scores or probabilities.
DISPLAY_MAX=(15.,35.,12.,12.)
MIN_FACE_PX=48
REFERENCE_S=.5

def measure(face):
    """Return current geometric measurements and quality status.

    Missing regions remain unavailable. No history or prediction is used here.
    """
    if face is None:return {}, "NO FACE"
    if min(face.box[2]-face.box[0],face.box[3]-face.box[1])<MIN_FACE_PX:return {}, "FACE SMALL"
    p=np.asarray(face.points,float);s=np.asarray(face.scores,float)
    if p.shape!=(106,2) or s.shape!=(106,):return {}, "LANDMARK SHAPE"
    good=np.isfinite(p).all(axis=1)&np.isfinite(s)&(s>0)
    if good.sum()<60:return {}, "LOW LANDMARKS"
    if any(a is None or not math.isfinite(a) for a in (face.yaw,face.pitch,face.roll)):return {}, "ANGLE N/A"
    if abs(face.yaw)>25 or abs(face.pitch)>20:return {}, "HEAD TURN"
    if not all(good[i] for group in EYES for i in group):return {}, "EYES N/A"
    eye=[p[list(group)].mean(axis=0) for group in EYES]
    eye.sort(key=lambda xy:xy[0])
    delta=eye[1]-eye[0];dist=float(np.linalg.norm(delta))
    if dist<14:return {}, "EYES SMALL"
    ex=delta/dist;ey=np.array([-ex[1],ex[0]])
    q=(p-(eye[0]+eye[1])/2)@np.stack((ex,ey),axis=1)*100/dist
    out={}
    if all(good[i] for i in MOUTH):
        left,right,top,bottom=q[list(MOUTH)]
        width=abs(right[0]-left[0]);mid=(top+bottom)/2
        gap=bottom[1]-top[1]
        if 25<=width<=175 and 20<=mid[1]<=200 and -2<=gap<=100:
            # Height of lip center relative to both corners.
            out["lip_lift"]=float(mid[1]-max(left[1],right[1]))
            out["mouth_gap"]=float(max(0.,gap))
    if all(good[i] for i in BROWS):
        bl,br,inner_l,inner_r=q[list(BROWS)]
        eye_gap=-(bl[1]+br[1])/2
        inner_gap=abs(inner_r[0]-inner_l[0])
        if 0<eye_gap<=100 and 0<inner_gap<=120:
            out["brow_height"]=float(eye_gap)
            out["brow_spacing"]=float(inner_gap)
    return out, "OBSERVED" if out else "REGION N/A"

class FacialGeometry:
    """Per-frame display only; short reference retained in memory until loss.

    Reference is a median of the first half-second of valid consecutive brow
    geometry, not a neutral expression. Reset after any invalid brow sample or
    a head-angle change. No identities, affect labels, or appearance matching.
    """
    def __init__(self,fps):
        self.ref_frames=max(3,round(fps*REFERENCE_S))
        self.reference_s=self.ref_frames/fps
        self.reference={}
        self.samples={}
        self.last={}
        self.recent={}
        self.values={}
        self.reasons={}
        self.signals={}

    def _reset(self,k):
        self.reference.pop(k,None);self.samples.pop(k,None);self.recent.pop(k,None)

    def update(self,frame,faces,slots):
        ids={i for i in slots if i is not None}
        for attr in ("reference","samples","last","recent"):
            d=getattr(self,attr);setattr(self,attr,{k:v for k,v in d.items() if k in ids})
        self.values={};self.reasons={};self.signals={}
        for k in ids:
            face=faces.get(k)
            if self.last.get(k)!=frame-1:self._reset(k)
            self.last[k]=frame
            m,reason=measure(face)
            if not m:
                self._reset(k);self.reasons[k]=reason;continue
            v={metric:m[metric] for metric in METRICS[:2] if metric in m}
            have_brows="brow_height" in m and "brow_spacing" in m
            if have_brows:
                pose=np.array([face.yaw,face.pitch],float)
                brow=np.array([m["brow_height"],m["brow_spacing"]],float)
                ref=self.reference.get(k)
                if ref is not None and np.max(np.abs(ref[1]-pose))>10:
                    self._reset(k);ref=None
                if ref is None:
                    hist=self.samples.setdefault(k,deque(maxlen=self.ref_frames))
                    if hist and np.max(np.abs(hist[0][1]-pose))>10:hist.clear()
                    hist.append((brow,pose))
                    if len(hist)==self.ref_frames:
                        ref=(np.median([a for a,_ in hist],axis=0),np.median([a for _,a in hist],axis=0))
                        self.reference[k]=ref;self.samples.pop(k,None)
                if ref is not None:
                    v["brow_up_delta"]=float(brow[0]-ref[0][0])
                    v["brow_in_delta"]=float(ref[0][1]-brow[1])
            else:
                self.reference.pop(k,None);self.samples.pop(k,None)
            recent=self.recent.setdefault(k,{})
            # Median of consecutive observed values only. Missing values reset.
            for metric in list(recent):
                if metric not in v:recent.pop(metric)
            for name,value in v.items():recent.setdefault(name,deque(maxlen=3)).append(value)
            val={name:float(np.median(recent[name])) for name in v}
            self.values[k]=val
            self.reasons[k]="OBSERVED" if len(val)==len(METRICS) else ("BROW REF WAIT" if have_brows else "REGION N/A")
            # Non-exclusive descriptive display thresholds, not trained labels.
            flags=[]
            for metric,threshold,label in (("lip_lift",3.,"LIP CORNERS UP"),("mouth_gap",8.,"MOUTH OPEN"),("brow_up_delta",4.,"BROW UP"),("brow_in_delta",4.,"BROWS IN")):
                if val.get(metric,float("-inf"))>=threshold:flags.append(label)
            self.signals[k]=flags
        return self.values

def synthetic_layout(points,cx,cy,idx,subject):
    """Inject artificial landmark topology into synthetic test circles only."""
    p=points.copy()
    # Eye centers 24 pixels apart; points arranged on their image plane.
    shifts={
        66:(-19,-9),70:(-5,-9),75:(5,-9),79:(19,-9),
        35:(-12,-18),44:(12,-18),37:(-6,-17),42:(6,-17),
        84:(-11,13),90:(11,13),98:(0,14),102:(0,15),
    }
    lip=max(0.,math.sin(idx*.22+subject*.7))*3.
    gape=max(0.,math.sin(idx*.27+subject))*6.
    brow=max(0.,math.sin(idx*.13+subject))*3.
    inward=max(0.,math.cos(idx*.17+subject))*2.
    for k,(x,y) in shifts.items():
        if k in (84,90):y-=lip
        if k==102:y+=gape
        if k in (35,44):y-=brow
        if k==37:x+=inward
        if k==42:x-=inward
        p[k]=[cx+x,cy+y]
    return p
