"""Dense facial geometry for Hailo-8 Face Landmarks Lite (192x192, 468 XYZ).
No face identity, emotion estimates, or metric 3D reconstruction.
"""
import math
import time
import numpy as np


def aligned_roi_side(side):
    """Expand a large square by at most 2*k-2 px for integer first-stage reduction."""
    if side<768 or side%192==0:
        return side
    k=side//384
    block=2*k
    return ((side+block-1)//block)*block


def stage_factor(side):
    """Skip first stage when direct AREA already has an exact integer ratio."""
    if side<768 or side%192==0:
        return 1
    for k in range(side//384,1,-1):
        if side%(2*k)==0:
            return k
    return 1


def add_time(detail,key,begin):
    if detail is not None:
        detail[key]=detail.get(key,0.)+(time.perf_counter()-begin)*1000


def square_roi(box,w,h,margin=1.35,align=False):
    """Unclipped, even-aligned square in source pixels; border padding is explicit."""
    x1,y1,x2,y2=np.asarray(box,dtype=float)*[w,h,w,h]
    side=int(2*math.ceil(max(x2-x1,y2-y1)*margin/2))
    if side<2:
        raise ValueError("degenerate face")
    if align:
        side=aligned_roi_side(side)
    x=int(2*math.floor(((x1+x2-side)/2)/2))
    y=int(2*math.floor(((y1+y2-side)/2)/2))
    return x,y,side


def i420_planes(buffer,w,h):
    """Return planar Y/U/V views; dimensions must be even and bytes tightly packed."""
    if w<=0 or h<=0 or w%2 or h%2:
        raise ValueError("I420 dimensions must be positive and even")
    data=np.frombuffer(buffer,np.uint8)
    y_size=w*h
    c_size=y_size//4
    if data.size!=y_size+2*c_size:
        raise ValueError("unexpected I420 buffer length")
    return (data[:y_size].reshape(h,w),
            data[y_size:y_size+c_size].reshape(h//2,w//2),
            data[y_size+c_size:].reshape(h//2,w//2))


def i420_allocate(w,h):
    """Allocate a packed I420 image and writable planar views."""
    packed=np.empty((h*3//2,w),np.uint8)
    return packed,i420_planes(packed,w,h)


def copy_yuv_crops(buffer,w,h,rois):
    """Copy only requested I420 planes from a shared frame; no full-res RGB conversion."""
    y_plane,u_plane,v_plane=i420_planes(buffer,w,h)
    result=[]
    for x,y,side in rois:
        if side<2 or any(v%2 for v in (x,y,side)):
            raise ValueError("I420 crop coordinates must be even-aligned")
        x0,y0=max(0,x),max(0,y)
        x1,y1=min(w,x+side),min(h,y+side)
        if x0>=x1 or y0>=y1:
            result.append(None);continue
        ww,hh=x1-x0,y1-y0
        local,planes=i420_allocate(ww,hh)
        # Assign strided source views directly to contiguous destination planes.
        # Avoid .reshape(-1) on strided slices, which made temporary copies.
        np.copyto(planes[0],y_plane[y0:y1,x0:x1])
        np.copyto(planes[1],u_plane[y0//2:y1//2,x0//2:x1//2])
        np.copyto(planes[2],v_plane[y0//2:y1//2,x0//2:x1//2])
        result.append((local,(x0-x,y0-y,x+side-x1,y+side-y1)))
    return result


def preprocess_crop_rgb(cv2,crop,detail=None):
    """Legacy v0.3 RGB-first preprocessing, retained for controlled A/B tests."""
    yuv,(left,top,right,bottom)=crop
    t=time.perf_counter()
    rgb=cv2.cvtColor(yuv,cv2.COLOR_YUV2RGB_I420)
    add_time(detail,"mesh_color",t)
    if left or top or right or bottom:
        t=time.perf_counter()
        rgb=cv2.copyMakeBorder(rgb,top,bottom,left,right,cv2.BORDER_CONSTANT,value=(114,114,114))
        add_time(detail,"mesh_padding",t)
    interp=cv2.INTER_AREA if max(rgb.shape[:2])>192 else cv2.INTER_LINEAR
    t=time.perf_counter()
    rgb=np.ascontiguousarray(cv2.resize(rgb,(192,192),interpolation=interp))
    add_time(detail,"mesh_resize_final",t)
    return rgb


def resize_i420_crop(cv2,crop,staged=False,detail=None):
    """Resize padded I420 planes at their native sampling rates.

    Keep the exact source square (including padding) and output geometry.
    Only the 192x192 model input is converted to RGB. Chroma resampling and
    RGB clipping happen in a different order, so this is not byte-identical
    to RGB-first resizing.
    """
    yuv,pads=crop
    if yuv.ndim!=2 or yuv.dtype!=np.uint8 or not yuv.flags.c_contiguous:
        raise ValueError("expected contiguous packed I420 crop")
    h=yuv.shape[0]*2//3
    w=yuv.shape[1]
    if yuv.shape[0]!=h*3//2:
        raise ValueError("invalid packed I420 height")
    left,top,right,bottom=pads
    if any(v<0 or v%2 for v in pads):
        raise ValueError("I420 padding must be nonnegative and even")
    side=w+left+right
    if side!=h+top+bottom:
        raise ValueError("padded face ROI must be square")
    src=i420_planes(yuv,w,h)
    packed,dst=i420_allocate(192,192)
    interpolation=cv2.INTER_AREA if side>192 else cv2.INTER_LINEAR
    k=stage_factor(side) if staged else 1
    for i,(plane,target) in enumerate(zip(src,dst)):
        factor=1 if i==0 else 2
        l,t,r,b=(p//factor for p in pads)
        # If padding boundaries align with the integer downsample blocks,
        # padding after stage 1 is equivalent and avoids a large padded allocation.
        pad_late=k>1 and not any(v%k for v in (l,t,r,b,*plane.shape))
        if not pad_late and (l or t or r or b):
            begin=time.perf_counter()
            plane=cv2.copyMakeBorder(plane,t,b,l,r,cv2.BORDER_CONSTANT,
                                     value=114 if i==0 else 128)
            add_time(detail,"mesh_padding",begin)
        if k>1:
            begin=time.perf_counter()
            ph,pw=plane.shape
            plane=cv2.resize(plane,(pw//k,ph//k),interpolation=cv2.INTER_AREA)
            add_time(detail,"mesh_resize_stage1",begin)
            if pad_late and (l or t or r or b):
                begin=time.perf_counter()
                plane=cv2.copyMakeBorder(plane,t//k,b//k,l//k,r//k,cv2.BORDER_CONSTANT,
                                         value=114 if i==0 else 128)
                add_time(detail,"mesh_padding",begin)
        length=192//factor
        begin=time.perf_counter()
        resized=cv2.resize(plane,(length,length),dst=target,interpolation=interpolation)
        if resized is not target and not np.shares_memory(resized,target):
            np.copyto(target,resized)
        add_time(detail,"mesh_resize_final",begin)
    return packed


def preprocess_crop(cv2,crop,mode="yuv",detail=None):
    """HEF normalization is compiled into the model; both paths return RGB UINT8."""
    if mode=="rgb":
        return preprocess_crop_rgb(cv2,crop,detail)
    if mode not in ("yuv","staged"):
        raise ValueError(f"unknown mesh preprocessing mode: {mode}")
    small=resize_i420_crop(cv2,crop,staged=mode=="staged",detail=detail)
    begin=time.perf_counter()
    rgb=np.ascontiguousarray(cv2.cvtColor(small,cv2.COLOR_YUV2RGB_I420))
    add_time(detail,"mesh_color",begin)
    return rgb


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
