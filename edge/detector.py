"""Detector input preparation and exact-frame overlapping 4K tiles."""
import numpy as np
from mesh import i420_planes,i420_allocate


def letterbox_i420(cv2,buffer,w,h):
    """Resize the three YUV planes before RGB conversion; preserve aspect and geometry.

    Even output dimensions are needed for I420. Letterbox padding is applied
    in RGB so the padding value stays exactly 114 as in the legacy path.
    Pixel values may differ from RGB-first due to chroma interpolation/clipping.
    """
    scale=min(640/w,640/h)
    rw=max(2,min(640,2*round(w*scale/2)))
    rh=max(2,min(640,2*round(h*scale/2)))
    left,top=(640-rw)//2,(640-rh)//2
    packed,dst=i420_allocate(rw,rh)
    interp=cv2.INTER_AREA if scale<=1 else cv2.INTER_LINEAR
    for source,target in zip(i420_planes(buffer,w,h),dst):
        resized=cv2.resize(source,(target.shape[1],target.shape[0]),dst=target,interpolation=interp)
        if not np.shares_memory(resized,target):
            np.copyto(target,resized)
    canvas=np.full((640,640,3),114,np.uint8)
    canvas[top:top+rh,left:left+rw]=cv2.cvtColor(packed,cv2.COLOR_YUV2RGB_I420)
    return canvas,(w,h,rw,rh,left,top)


def tile_regions(w,h):
    """2x2 tiles, each ~60% of full width/height, even I420 coordinates."""
    if min(w,h)<4 or w%2 or h%2:
        raise ValueError("invalid tile dimensions")
    tw=min(w-2,max(2,2*round(.6*w/2)))
    th=min(h-2,max(2,2*round(.6*h/2)))
    return [(x,y,tw,th) for y in (0,h-th) for x in (0,w-tw)]


def copy_tiles(buffer,w,h,regions):
    """Copy rectangular I420 crops privately under the exact-frame ring lock."""
    src=i420_planes(buffer,w,h)
    result=[]
    for x,y,tw,th in regions:
        if any(a%2 for a in (x,y,tw,th)) or min(x,y)<0 or min(tw,th)<=0 or x+tw>w or y+th>h:
            raise ValueError("invalid I420 tile")
        packed,dst=i420_allocate(tw,th)
        for i,(plane,target) in enumerate(zip(src,dst)):
            f=1 if i==0 else 2
            np.copyto(target,plane[y//f:(y+th)//f,x//f:(x+tw)//f])
        result.append(packed)
    return result


def restore_tile(face,region,w,h):
    """Translate a tile-normalized box and keypoints into full-frame coordinates."""
    x,y,tw,th=region
    box=np.asarray(face["box"],dtype=float).reshape(2,2)
    points=np.asarray(face["points"],dtype=float).copy()
    origin=np.array([x,y],dtype=float)
    scale=np.array([tw,th],dtype=float)
    norm=np.array([w,h],dtype=float)
    box=((box*scale+origin)/norm).clip(0,1)
    points[:,:2]=(points[:,:2]*scale+origin)/norm
    return dict(face,box=box.round(5).ravel().tolist(),points=points.round(5).tolist(),
                detection_source="tile")
