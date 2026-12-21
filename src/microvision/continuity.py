"""Bounded display continuity, explicitly separated from measurements.

No cross-clip identity association. Last-observation drawings are labeled HOLD
and excluded from raw analytics. No face image is written outside the video.
"""
from dataclasses import replace
import numpy as np

def smooth_points(previous,current,valid,scale):
    out=np.asarray(current,dtype=float).copy()
    old=np.asarray(previous,dtype=float)
    if old.shape!=out.shape:return out
    valid=valid & np.isfinite(old).all(axis=1) & np.isfinite(out).all(axis=1)
    # Respond quickly to large motion, damp small detector jitter.
    distance=np.linalg.norm(out[valid]-old[valid],axis=1)
    alpha=np.clip(.44+distance/max(scale*.35,1),.44,1)
    out[valid]=old[valid]*(1-alpha[:,None])+out[valid]*alpha[:,None]
    return out

class VisualContinuity:
    def __init__(self,body_threshold=.35,hold_frames=7):
        self.threshold=body_threshold
        self.hold_frames=max(0,hold_frames)
        self.body={}
        self.face={}
        self.face_tiles={}  # ephemeral, already annotated tile; cleared on expiry
        self.body_hold={}
        self.face_hold={}

    def invalidate(self,ids):
        """Discard display caches when track association is ambiguous."""
        for key in ids:
            self.body.pop(key,None);self.face.pop(key,None);self.face_tiles.pop(key,None)

    def update(self,frame,tracks,faces,slot_ids):
        selected={i for i in slot_ids if i is not None}
        current={t.id:t for t in tracks}
        allowed=selected|set(current)
        self.body={k:v for k,v in self.body.items() if k in allowed and frame-v[0]<=max(1,self.hold_frames)}
        self.face={k:v for k,v in self.face.items() if k in selected and frame-v[0]<=max(1,self.hold_frames)}
        self.face_tiles={k:v for k,v in self.face_tiles.items() if k in self.face}
        self.body_hold={};self.face_hold={}
        render_tracks=[];render_faces={}
        for t in tracks:
            d=t.detection
            previous=self.body.get(t.id)
            points=d.points.copy()
            if previous and previous[0]==frame-1:
                pd=previous[1].detection
                if pd.points.shape==points.shape:
                    valid=(pd.scores>=self.threshold)&(d.scores>=self.threshold)
                    points=smooth_points(pd.points,points,valid,max(d.box[3]-d.box[1],30))
            td=replace(d,points=points,scores=d.scores.copy(),box=d.box.copy())
            visual=replace(t,detection=td,velocity=t.velocity.copy())
            self.body[t.id]=(frame,visual)
            render_tracks.append(visual)
        for id_ in selected-set(current):
            previous=self.body.get(id_)
            if previous and frame-previous[0]<=self.hold_frames:
                self.body_hold[id_]=(frame-previous[0],previous[1])
        for id_,f in faces.items():
            old=self.face.get(id_)
            points=f.points.copy()
            if old and old[0]==frame-1:
                pf=old[1]
                if pf.points.shape==points.shape:
                    valid=(pf.scores>0)&(f.scores>0)
                    points=smooth_points(pf.points,points,valid,max(f.box[2]-f.box[0],f.box[3]-f.box[1],15))
            visual=replace(f,points=points,scores=f.scores.copy())
            self.face[id_]=(frame,visual);render_faces[id_]=visual
        for id_ in selected-set(faces):
            old=self.face.get(id_)
            if old and frame-old[0]<=self.hold_frames:
                self.face_hold[id_]=(frame-old[0],old[1])
        return render_tracks,render_faces
