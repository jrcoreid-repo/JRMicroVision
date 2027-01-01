"""Small CPU PnP estimate from six exact-frame dense face landmarks.

Generic face geometry, not subject-specific. A camera calibration improves the
intrinsics but does not validate absolute head angles. No identity or gaze model.
"""
import json
import math
import numpy as np
from head_pose_format import ANGLE_KEYS

# Origin: nose tip. x=image-right, y=down, z=into scene at frontal pose.
# Approximate non-coplanar generic facial geometry; arbitrary consistent units.
INDICES=(1,152,33,263,61,291)
MODEL=np.array([[0,0,0],[0,62,18],[-32,-28,24],[32,-28,24],[-23,28,20],[23,28,20]],dtype=np.float64)
AXES=np.array([[0,0,0],[30,0,0],[0,30,0],[0,0,-30]],dtype=np.float64)
MIN_FACE=64
MAX_REL_ERROR=.08

def camera_model(width,height,hfov=70.,calibration=None):
    if calibration:
        with open(calibration,encoding="utf-8") as f:d=json.load(f)
        if d.get("resolution")!=[width,height]:raise ValueError("Head pose calibration must match source resolution")
        k=np.asarray(d["camera_matrix"],dtype=np.float64);dist=np.asarray(d["distortion"],dtype=np.float64).reshape(-1)
        if k.shape!=(3,3) or not np.isfinite(k).all() or k[0,0]<=0 or k[1,1]<=0 or not np.allclose(k[2],[0,0,1]) or len(dist) not in (4,5,8,12,14) or not np.isfinite(dist).all():raise ValueError("Invalid camera calibration")
        return k,dist,"calibrated",None
    if not 20<=hfov<=150:raise ValueError("Invalid approximate horizontal FOV")
    focal=width/(2*math.tan(math.radians(hfov)/2))
    return np.array([[focal,0,width/2],[0,focal,height/2],[0,0,1]],dtype=np.float64),np.zeros(5),"approximate",hfov

def angles_from_rotation(rot):
    """R = Rz Ry Rx; positive pitch-down, yaw-image-right, roll-clockwise."""
    sy=math.hypot(rot[0,0],rot[1,0])
    if sy<1e-6:return None  # Euler singularity
    return tuple(math.degrees(v) for v in (math.atan2(rot[2,1],rot[2,2]),-math.atan2(-rot[2,0],sy),math.atan2(rot[1,0],rot[0,0])))

class HeadPoseEstimator:
    def __init__(self,cv2,width,height,hfov=70.,calibration=None):
        self.cv2=cv2;self.w=width;self.h=height
        self.k,self.dist,self.mode,self.hfov=camera_model(width,height,hfov,calibration)
    def _fit(self,xy,size,seed=None):
        cv=self.cv2
        args={} if seed is None else dict(rvec=seed[0],tvec=seed[1],useExtrinsicGuess=True)
        try:
            ok,r,t=cv.solvePnP(MODEL,xy,self.k,self.dist,flags=cv.SOLVEPNP_ITERATIVE,**args)
            if not ok or not np.isfinite(r).all() or not np.isfinite(t).all():
                return None,dict(reason="solver_failed")
            rot=cv.Rodrigues(r)[0]
            if t.reshape(-1)[2]<=0 or np.any((MODEL@rot.T+t.reshape(1,3))[:,2]<=0):
                return None,dict(reason="negative_depth")
            fitted=cv.projectPoints(MODEL,r,t,self.k,self.dist)[0].reshape(-1,2)
            err=float(np.sqrt(np.mean(np.sum((fitted-xy)**2,axis=1))))
            if not math.isfinite(err):return None,dict(reason="nonfinite_error")
            diag=dict(reprojection_px=round(err,3),relative_error=round(err/size,5))
            values=angles_from_rotation(rot)
            if values is None:return None,dict(diag,reason="euler_singularity")
            if any(abs(v)>85 for v in values):return None,dict(diag,reason="angle_limit")
            if err/size>MAX_REL_ERROR:return None,dict(diag,reason="reprojection_limit")
            return (r,t,values),diag
        except cv.error:
            return None,dict(reason="opencv_error")

    def _frontal_seed(self,xy):
        # Eye span gives a positive-depth scale; undistort into camera rays.
        # This is only a numerical starting point, not a reported estimate.
        rays=self.cv2.undistortPoints(xy.reshape(-1,1,2),self.k,self.dist).reshape(-1,2)
        eye=rays[3]-rays[2]
        span=float(np.linalg.norm(eye))
        if not math.isfinite(span) or span<=1e-7:return None
        depth=64./span
        roll=math.atan2(eye[1],eye[0])
        return (np.array([[0.],[0.],[roll]],dtype=np.float64),
                np.array([[rays[0,0]*depth],[rays[0,1]*depth],[depth]],dtype=np.float64))

    def estimate(self,face,seq,ts):
        out=dict(frame_id=seq,sensor_ns=ts,mode=self.mode,hfov_deg=self.hfov,status="mesh_unavailable")
        if face.get("mesh_status")!="ok":return out
        try:
            b=np.asarray(face["box"],dtype=np.float64)
            size=min((b[2]-b[0])*self.w,(b[3]-b[1])*self.h)
            if not math.isfinite(size) or size<MIN_FACE:return dict(out,status="small")
            pts=np.array([face["mesh"][i][:2] for i in INDICES],dtype=np.float64)
            if pts.shape!=(6,2) or not np.isfinite(pts).all() or not ((pts>=0)&(pts<=1)).all():return dict(out,status="invalid_landmarks")
            xy=pts*[self.w,self.h]
            if np.linalg.norm(xy[2]-xy[3])<size*.18:return dict(out,status="invalid_landmarks")
            fit,diag=self._fit(xy,size)
            solver="iterative"
            if fit is None:
                out["primary_reason"]=diag.get("reason")
                seed=self._frontal_seed(xy)
                if seed is not None:
                    fit,diag=self._fit(xy,size,seed)
                    solver="frontal_seed"
            out.update(diag,solver=solver)
            if fit is None:return dict(out,status="fit_rejected")
            r,t,values=fit
            out.update(status="ok",**{k:round(v,1) for k,v in zip(ANGLE_KEYS,values)})
            projected=self.cv2.projectPoints(AXES,r,t,self.k,self.dist)[0].reshape(-1,2)/[self.w,self.h]
            if np.isfinite(projected).all() and ((projected>=0)&(projected<=1)).all():
                out["axes"]=projected.round(6).tolist()
            else:
                out["axes_reason"]="outside_frame"
            return out
        except (KeyError,ValueError,TypeError,IndexError,OverflowError,self.cv2.error):
            return dict(out,status="fit_rejected",reason="invalid_input_or_opencv_error")
