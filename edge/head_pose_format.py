"""Pure-Python validation used by the viewer and offline exporter, not an estimator."""
import math
AXIS_COLORS=("#f07b75","#75dfac","#80adff")
ANGLE_KEYS=("pitch_deg","yaw_deg","roll_deg")
def finite(v):return type(v) in (int,float) and math.isfinite(v)
def record(face,frame_id,sensor_ns):
    if type(frame_id) is not int or type(sensor_ns) is not int or frame_id<0 or sensor_ns<0:return None
    hp=face.get("head_pose")
    if not isinstance(hp,dict) or hp.get("frame_id")!=frame_id or hp.get("sensor_ns")!=sensor_ns:return None
    if hp.get("mode") not in ("approximate","calibrated") or not isinstance(hp.get("status"),str):return None
    return hp
def angles(hp):
    if not hp or hp.get("status")!="ok":return None
    values=tuple(hp.get(k) for k in ANGLE_KEYS)
    return values if all(finite(v) and -180<=v<=180 for v in values) else None
def axes(hp):
    if angles(hp) is None:return None
    a=hp.get("axes")
    if not isinstance(a,list) or len(a)!=4:return None
    if not all(isinstance(p,list) and len(p)==2 and all(finite(v) and 0<=v<=1 for v in p) for p in a):return None
    return a
