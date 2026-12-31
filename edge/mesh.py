"""Dense facial geometry for Hailo-8 Face Landmarks Lite (192x192, 468 XYZ).
No face identity, emotion estimates, or metric 3D reconstruction.
"""
import math
import numpy as np


def square_roi(box,w,h,margin=1.35):
    """Unclipped, even-aligned square in source pixels; border padding is explicit."""
    x1,y1,x2,y2=np.asarray(box,dtype=float)*[w,h,w,h]
    side=int(2*math.ceil(max(x2-x1,y2-y1)*margin/2))
    if side<2:
        raise ValueError("degenerate face")
    x=int(2*math.floor(((x1+x2-side)/2)/2))
    y=int(2*math.floor(((y1+y2-side)/2)/2))
    return x,y,side


def copy_yuv_crops(buffer,w,h,rois):
    """Copy only requested I420 planes from a shared frame; no full-resolution RGB conversion."""
    expected=w*h*3//2
    if len(buffer)!=expected or w%2 or h%2:
        raise ValueError("unexpected I420 buffer")
    data=np.frombuffer(buffer,np.uint8)
    y_plane=data[:w*h].reshape(h,w)
    u_plane=data[w*h:w*h+w*h//4].reshape(h//2,w//2)
    v_plane=data[w*h+w*h//4:].reshape(h//2,w//2)
    result=[]
    for x,y,side in rois:
        x0,y0=max(0,x),max(0,y)
        x1,y1=min(w,x+side),min(h,y+side)
        if x0>=x1 or y0>=y1:
            result.append(None);continue
        ww,hh=x1-x0,y1-y0
        local=np.empty(ww*hh*3//2,np.uint8)
        local[:ww*hh]=y_plane[y0:y1,x0:x1].reshape(-1)
        local[ww*hh:ww*hh+ww*hh//4]=u_plane[y0//2:y1//2,x0//2:x1//2].reshape(-1)
        local[ww*hh+ww*hh//4:]=v_plane[y0//2:y1//2,x0//2:x1//2].reshape(-1)
        result.append((local.reshape(hh*3//2,ww),(x0-x,y0-y,x+side-x1,y+side-y1)))
    return result


def preprocess_crop(cv2,crop):
    """Pad clipped square then resize; HEF normalization is compiled into the net."""
    yuv,(left,top,right,bottom)=crop
    rgb=cv2.cvtColor(yuv,cv2.COLOR_YUV2RGB_I420)
    if left or top or right or bottom:
        rgb=cv2.copyMakeBorder(rgb,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
    interp=cv2.INTER_AREA if max(rgb.shape[:2])>192 else cv2.INTER_LINEAR
    return np.ascontiguousarray(cv2.resize(rgb,(192,192),interpolation=interp))


def output_vector(outputs,name,size):
    found=[v for k,v in outputs.items() if k.rsplit("/",1)[-1]==name]
    if len(found)!=1:
        raise ValueError(f"landmark output {name} missing/ambiguous")
    a=np.asarray(found[0],dtype=np.float32).reshape(-1)
    if a.size!=size or not np.isfinite(a).all():
        raise ValueError(f"invalid {name} output: expected {size} finite values, got {a.size}")
    return a


def geometry_ratios(xy):
    """Uncalibrated visible geometry, not expression/emotion labels."""
    def ratio(a,b,c,d):
        chosen=xy[[a,b,c,d]]
        if not np.isfinite(chosen).all():
            return None
        width=np.linalg.norm(xy[c]-xy[d])
        if width<1e-6: return None
        return round(float(np.linalg.norm(xy[a]-xy[b])/width),4)
    return dict(eye_opening_a=ratio(159,145,33,133),
                eye_opening_b=ratio(386,374,362,263),
                mouth_opening=ratio(13,14,61,291))


def decode_mesh(outputs,roi,w,h,presence_threshold=.5):
    """conv22 is 468 XYZ coordinates in model pixels; conv25 is post-sigmoid presence.
    Return normalized source XY and non-metric Z in ROI-width units.
    """
    presence=float(output_vector(outputs,"conv25",1)[0])
    if not -.02<=presence<=1.02:
        raise ValueError(f"unexpected face presence range: {presence}")
    presence=min(1.,max(0.,presence))
    raw=output_vector(outputs,"conv22",1404).reshape(468,3)
    res={"mesh_presence":round(presence,4),"mesh_status":"below_presence"}
    if presence<presence_threshold:
        return res
    x,y,side=roi
    points=raw.astype(np.float64,copy=True)
    points[:,0]=x+points[:,0]*side/192
    points[:,1]=y+points[:,1]*side/192
    xy=points[:,:2].copy()
    in_frame=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    # No ratio based on an out-of-frame point, even when presence is high.
    xy[~in_frame]=np.nan
    ratios=geometry_ratios(xy)
    points[:,0]/=w
    points[:,1]/=h
    points[:,2]/=192
    # Round to reduce JSON and avoid conveying more precision than quantized model.
    res.update(mesh_status="ok",mesh=points.round(5).tolist(),
               mesh_visible=int(in_frame.sum()),geometry=ratios)
    return res
