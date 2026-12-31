"""Hailo-only network inference with CPU letterbox, decoding and NMS."""
from contextlib import ExitStack
from collections import defaultdict, deque
from pathlib import Path
import time
import numpy as np
from shared import encode_json
from workers import configure_opencv
from mesh import square_roi, copy_yuv_crops, preprocess_crop, decode_mesh, stage_factor

POSE = "/usr/share/hailo-models/yolov8s_pose_h8.hef"
FACE = "/usr/share/hailo-models/scrfd_2.5g_h8l.hef"
MESH = str(Path(__file__).resolve().parent.parent / "models" / "face_landmarks_lite.hef")


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-80,80)))


def tensor(outputs, name, n, channels):
    matches=[v for k,v in outputs.items() if k.rsplit("/",1)[-1]==name]
    if len(matches)!=1:
        raise ValueError(f"Expected one tensor {name}; got {list(outputs)}")
    a=np.asarray(matches[0],dtype=np.float32)
    if a.shape==(1,n,n,channels):
        a=a[0]
    if a.shape!=(n,n,channels):
        raise ValueError(f"{name} shape {a.shape}, expected {(n,n,channels)}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name}: nonfinite output")
    return a


def probabilities(a):
    # These specific HEFs expose post-sigmoid class scores.
    if a.min() < -.02 or a.max() > 1.02:
        raise ValueError("Unexpected class-score range: check HEF output contract")
    return a.clip(0,1)


def suppress(boxes,scores,threshold=.45,limit=200):
    if len(scores)==0:
        return []
    order=np.argsort(-scores)[:2000]
    keep=[]
    area=np.maximum(0,boxes[:,2]-boxes[:,0])*np.maximum(0,boxes[:,3]-boxes[:,1])
    while len(order) and len(keep)<limit:
        i=order[0]; keep.append(int(i)); remaining=order[1:]
        xy1=np.maximum(boxes[i,:2],boxes[remaining,:2])
        xy2=np.minimum(boxes[i,2:],boxes[remaining,2:])
        inter=np.prod(np.maximum(0,xy2-xy1),axis=1)
        iou=inter/np.maximum(area[i]+area[remaining]-inter,1e-6)
        order=remaining[iou<=threshold]
    return keep


def restore(points, geometry):
    # Normalized full preview coordinates; no stretch/crop of the classroom.
    w,h,rw,rh,left,top=geometry
    out=np.array(points,dtype=np.float32,copy=True)
    out[...,0]=(out[...,0]-left)/rw
    out[...,1]=(out[...,1]-top)/rh
    return out


def pack(boxes,scores,points,geometry):
    if not len(scores): return []
    boxes=np.asarray(boxes).reshape(-1,2,2)
    boxes=restore(boxes,geometry).reshape(-1,4).clip(0,1)
    points=restore(points,geometry)
    valid=(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    boxes,scores,points=boxes[valid],scores[valid],points[valid]
    result=[]
    for i in suppress(boxes,scores):
        p=points[i].copy()
        # Points in padding or outside the source image are not valid observations.
        outside=(p[:,0]<0)|(p[:,0]>1)|(p[:,1]<0)|(p[:,1]>1)
        p[outside,2]=0
        result.append({"box":boxes[i].round(5).tolist(),
                       "score":round(float(scores[i]),4),
                       "points":p.round(5).tolist()})
    return result


def decode_pose(outputs,geometry,threshold=.35):
    boxes=[]; scores=[]; points=[]
    for stride,b,s,k in [(8,43,44,45),(16,57,58,59),(32,70,71,72)]:
        n=640//stride
        score=probabilities(tensor(outputs,f"conv{s}",n,1)[...,0])
        y,x=np.where(score>=threshold)
        if not len(x): continue
        reg=tensor(outputs,f"conv{b}",n,64)[y,x].reshape(-1,4,16)
        weights=np.exp(reg-reg.max(axis=-1,keepdims=True))
        dist=(weights*np.arange(16)).sum(-1)/weights.sum(-1)*stride
        center=(np.stack((x,y),axis=1)+.5)*stride
        boxes.extend(np.column_stack((center-dist[:,:2],center+dist[:,2:])))
        kp=tensor(outputs,f"conv{k}",n,51)[y,x].reshape(-1,17,3).copy()
        kp[:,:,:2]=(kp[:,:,:2]*2+np.stack((x,y),axis=1)[:,None,:])*stride
        kp[:,:,2]=sigmoid(kp[:,:,2])
        points.extend(kp); scores.extend(score[y,x])
    return pack(np.asarray(boxes),np.asarray(scores),np.asarray(points),geometry)


def decode_face(outputs,geometry,threshold=.5):
    boxes=[]; scores=[]; points=[]
    for stride,b,s,k in [(8,43,42,44),(16,50,49,51),(32,56,55,57)]:
        n=640//stride
        score=probabilities(tensor(outputs,f"conv{s}",n,2))
        y,x,a=np.where(score>=threshold)
        if not len(x): continue
        center=np.stack((x,y),axis=1)*stride
        dist=tensor(outputs,f"conv{b}",n,8).reshape(n,n,2,4)[y,x,a]*stride
        boxes.extend(np.column_stack((center-dist[:,:2],center+dist[:,2:])))
        kp=tensor(outputs,f"conv{k}",n,20).reshape(n,n,2,5,2)[y,x,a]*stride+center[:,None,:]
        # SCRFD here has no separate landmark confidence; use face score.
        points.extend(np.concatenate((kp,np.broadcast_to(score[y,x,a,None,None],(len(x),5,1))),axis=2))
        scores.extend(score[y,x,a])
    return pack(np.asarray(boxes),np.asarray(scores),np.asarray(points),geometry)


def letterbox(cv2,bgr):
    h,w=bgr.shape[:2]
    scale=min(640/w,640/h)
    rw,rh=round(w*scale),round(h*scale)
    left,top=(640-rw)//2,(640-rh)//2
    image=np.full((640,640,3),114,np.uint8)
    image[top:top+rh,left:left+rw]=cv2.resize(bgr,(rw,rh),interpolation=cv2.INTER_AREA)[:,:,::-1]
    return image,(w,h,rw,rh,left,top)


def open_model(stack,device,path):
    """VStreams perform host layout conversion and dequantization (FLOAT32)."""
    from hailo_platform import (HEF, ConfigureParams, HailoStreamInterface,
        InputVStreamParams, OutputVStreamParams, InferVStreams, FormatType)
    if not Path(path).is_file(): raise FileNotFoundError(path)
    hef=HEF(path)
    groups=device.configure(hef,ConfigureParams.create_from_hef(hef,interface=HailoStreamInterface.PCIe))
    if len(groups)!=1: raise RuntimeError("Expected one HEF network group")
    group=groups[0]
    inp=InputVStreamParams.make(group,format_type=FormatType.UINT8)
    out=OutputVStreamParams.make(group,format_type=FormatType.FLOAT32)
    pipe=stack.enter_context(InferVStreams(group,inp,out))
    name=hef.get_input_vstream_infos()[0].name
    return lambda rgb: pipe.infer({name:np.ascontiguousarray(rgb[None,...])})


class Profiler:
    def __init__(self):
        self.history=defaultdict(lambda:deque(maxlen=120))
        self.summary={}
        self.refreshed=0.

    def update(self, timings):
        for name,ms in timings.items():
            self.history[name].append(ms)
        now=time.monotonic()
        if now-self.refreshed>=1:
            self.summary={name:dict(samples=len(values),mean=round(float(np.mean(values)),2),
                                    p95=round(float(np.percentile(values,95)),2))
                          for name,values in self.history.items()}
            self.refreshed=now
        return self.summary


def add_mesh(cfg,cv2,model,main,seq,ts,faces,timings):
    """Select a bounded number of faces and copy ROIs from the exact full-res frame."""
    counts=dict(detected=len(faces),eligible=0,attempted=0,accepted=0,
                skipped_small=0,skipped_budget=0,skipped_expired=0,below_presence=0,roi_details=[])
    w,h=cfg.width,cfg.height
    candidates=[]
    for i,face in enumerate(faces):
        x1,y1,x2,y2=face["box"]
        size=min((x2-x1)*w,(y2-y1)*h)
        face["source_face_min_px"]=round(size,1)
        if size<cfg.mesh_min_px:
            face["mesh_status"]="small"
            counts["skipped_small"]+=1
        else:
            candidates.append((size,i))
    counts["eligible"]=len(candidates)
    # Largest first for this experimental baseline; no hidden exclusion.
    candidates.sort(key=lambda item:(-item[0],item[1]))
    for _,i in candidates[cfg.mesh_max_faces:]:
        faces[i]["mesh_status"]="budget"
        counts["skipped_budget"]+=1
    selected=[i for _,i in candidates[:cfg.mesh_max_faces]]
    if not selected: return counts
    t=time.monotonic()
    rois=[square_roi(faces[i]["box"],w,h,cfg.mesh_margin,align=cfg.mesh_preprocess=="staged") for i in selected]
    crops=main.read_exact(seq,ts,lambda buf:copy_yuv_crops(buf,w,h,rois))
    timings["mesh_crop"]=(time.monotonic()-t)*1000
    if crops is None:
        for i in selected: faces[i]["mesh_status"]="expired"
        counts["skipped_expired"]=len(selected)
        return counts
    for i,roi,crop in zip(selected,rois,crops):
        if crop is None:
            faces[i]["mesh_status"]="outside"
            counts["skipped_expired"]+=1
            continue
        packed,pads=crop
        crop_h=packed.shape[0]*2//3
        crop_w=packed.shape[1]
        factor=stage_factor(roi[2]) if cfg.mesh_preprocess=="staged" else 1
        counts["roi_details"].append(dict(source=[crop_w,crop_h],square=roi[2],
                                          padding=list(pads),stage_factor=factor))
        t=time.monotonic()
        rgb=preprocess_crop(cv2,crop,cfg.mesh_preprocess,timings)
        timings["mesh_preprocess"]=timings.get("mesh_preprocess",0)+(time.monotonic()-t)*1000
        t=time.monotonic()
        out=model(rgb)
        timings["mesh_infer"]=timings.get("mesh_infer",0)+(time.monotonic()-t)*1000
        t=time.monotonic()
        faces[i].update(decode_mesh(out,roi,w,h,cfg.mesh_presence))
        timings["mesh_decode"]=timings.get("mesh_decode",0)+(time.monotonic()-t)*1000
        counts["attempted"]+=1
        if faces[i]["mesh_status"]=="ok": counts["accepted"]+=1
        else: counts["below_presence"]+=1
    return counts


def inference(cfg,stop,source,target,stats,main=None):
    from hailo_platform import VDevice,HailoSchedulingAlgorithm
    cv2=configure_opencv(cfg.cv_threads)
    params=VDevice.create_params()
    params.scheduling_algorithm=HailoSchedulingAlgorithm.ROUND_ROBIN
    # One VDevice owner; all model invocations are scheduled within this process.
    with ExitStack() as stack:
        dev=stack.enter_context(VDevice(params))
        pose=open_model(stack,dev,cfg.pose_model)
        face=open_model(stack,dev,cfg.face_model) if cfg.ai in ("both","mesh") else None
        mesh=open_model(stack,dev,cfg.mesh_model) if cfg.ai=="mesh" else None
        profile=Profiler()
        last=0
        next_time=0.
        while not stop.is_set():
            if time.monotonic()<next_time:
                stop.wait(.005); continue
            frame=source.get(last)
            if frame is None: stop.wait(.005); continue
            seq,ts,payload=frame
            start=time.monotonic()
            timings={}
            a=np.frombuffer(payload,np.uint8).reshape(cfg.preview_height*3//2,cfg.preview_width)
            rgb,geo=letterbox(cv2,cv2.cvtColor(a,cv2.COLOR_YUV2BGR_I420))
            timings["preprocess"]=(time.monotonic()-start)*1000
            t=time.monotonic()
            pose_outputs=pose(rgb)
            timings["pose_infer"]=(time.monotonic()-t)*1000
            t=time.monotonic()
            poses=decode_pose(pose_outputs,geo,cfg.pose_threshold)
            timings["pose_decode"]=(time.monotonic()-t)*1000
            faces=[]
            if face:
                t=time.monotonic()
                face_outputs=face(rgb)
                timings["face_infer"]=(time.monotonic()-t)*1000
                t=time.monotonic()
                faces=decode_face(face_outputs,geo,cfg.face_threshold)
                timings["face_decode"]=(time.monotonic()-t)*1000
            mesh_counts=add_mesh(cfg,cv2,mesh,main,seq,ts,faces,timings) if mesh else None
            timings["total"]=(time.monotonic()-start)*1000
            summary=profile.update(timings)
            meta=encode_json(dict(frame_id=seq,sensor_ns=ts,poses=poses,faces=faces,
                                  inference_ms=round(timings["total"],2),
                                  timings_ms={k:round(v,2) for k,v in timings.items()},
                                  rolling_ms=summary,mesh_counts=mesh_counts,
                                  mesh_preprocess_mode=cfg.mesh_preprocess if mesh else None,mode=cfg.ai))
            target.put(seq,ts,meta)
            stats.update(skipped=max(0,seq-last-1),elapsed=time.monotonic()-start,size=len(meta))
            last=seq
            next_time=start+1/cfg.ai_fps
