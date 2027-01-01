"""Opt-in, locally evaluated facial-expression category experiment.

Model labels are visual expression classes, NOT inferred inner emotion,
attention, engagement, identity or a score of a person. No files written.
Uses OpenCV Zoo MobileFaceNet, verified model bytes and its documented
112x112 RGB alignment/normalization. CPU-only independent worker.
Reference (Apache-2.0): https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition
"""
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from mesh import square_roi,copy_yuv_crops,preprocess_crop
from shared import encode_json
from workers import configure_opencv

LABELS=("Angry","Disgust","Fearful","Happy","Neutral","Sad","Surprised")
MODEL_NAME="facial_expression_recognition_mobilefacenet_2022july.onnx"
MODEL_SHA256="4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"
MODEL=str(Path(__file__).resolve().parent.parent/"models"/MODEL_NAME)
# Standard five-point destination reported in the OpenCV Zoo reference.
DEST=np.array([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
               [41.5493,92.3655],[70.7299,92.2041]],dtype=np.float64)
MAX_AGE_NS=2_500_000_000


def verify_model(path):
    with open(path,"rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    if h.hexdigest()!=MODEL_SHA256:
        raise ValueError("Expression model SHA256 differs from the pinned OpenCV Zoo model")


def normalize_scores(output,mode="auto"):
    """Return normalized model scores; not calibrated emotion probabilities.

    The reference uses argmax of the seven outputs. The graph may expose
    already normalized values or activations; detect probability-like
    vectors in auto mode, otherwise use a stable softmax. Explicit mode
    permits a controlled comparison. No semantic inference from a score.
    """
    v=np.asarray(output,dtype=np.float64).reshape(-1)
    if v.size!=len(LABELS) or not np.isfinite(v).all():
        raise ValueError("Expected seven finite expression outputs")
    if mode=="auto":
        mode="probabilities" if v.min()>=-1e-6 and abs(v.sum()-1)<.005 else "logits"
    if mode=="probabilities":
        if v.min()<-1e-6 or abs(v.sum()-1)>=.005:
            raise ValueError("Expression output is not a probability-like vector")
        v=np.maximum(v,0)
    elif mode=="logits":
        v=np.exp(v-v.max())
    else:
        raise ValueError("Unsupported expression score mode")
    v=v/v.sum()
    return [round(float(x),5) for x in v],mode


def points_for_face(face,w,h,min_px):
    # Only try a sufficiently large, currently accepted mesh observation.
    if face.get("mesh_status")!="ok":
        return None
    box=face.get("box")
    pts=np.asarray(face.get("points",[]),dtype=float)
    if box is None or len(box)!=4 or pts.shape!=(5,3) or not np.isfinite(pts).all():
        return None
    x1,y1,x2,y2=box
    if min((x2-x1)*w,(y2-y1)*h)<min_px or pts[:,2].min()<.5 or (pts[:,:2]<0).any() or (pts[:,:2]>1).any():
        return None
    xy=pts[:,:2]*[w,h]
    # SCRFD five point layout: eyes, nose, mouth corners. Orient left to
    # right in image space to match the reference's nonreflective template.
    xy[:2]=xy[:2][np.argsort(xy[:2,0])]
    xy[3:]=xy[3:][np.argsort(xy[3:,0])]
    eye_dist=np.linalg.norm(xy[1]-xy[0])
    if eye_dist<min_px*.20 or xy[3:,1].mean()<=xy[:2,1].mean():
        return None
    return xy


def similarity(src,dst=DEST):
    """Least-squares non-reflecting 2D similarity transform (2x3)."""
    src=np.asarray(src,dtype=float);dst=np.asarray(dst,dtype=float)
    if src.shape!=(5,2) or dst.shape!=(5,2):
        raise ValueError("Expected five points")
    x,y=src.T
    mat=np.vstack([np.column_stack([x,-y,np.ones(5),np.zeros(5)]),
                   np.column_stack([y,x,np.zeros(5),np.ones(5)])])
    fit,_,rank,_=np.linalg.lstsq(mat,np.concatenate([dst[:,0],dst[:,1]]),rcond=None)
    a,b,tx,ty=fit
    if rank!=4 or a*a+b*b<1e-8:
        raise ValueError("Degenerate alignment")
    transform=np.array([[a,-b,tx],[b,a,ty]],dtype=np.float32)
    projected=src@transform[:,:2].T+transform[:,2]
    err=float(np.sqrt(np.mean(np.sum((projected-dst)**2,axis=1))))
    return transform,err


def prepare_input(cv2,crop,roi,xy):
    # Downsample I420 before converting. Use the same un-clipped ROI
    # geometry including explicit padding, then align the 192 RGB image.
    x,y,side=roi
    small=(xy-[x,y])*192/side
    transform,error=similarity(small)
    if error>12:  # conservative alignment residual test in 112 model pixels
        return None
    rgb=preprocess_crop(cv2,crop,"staged")
    aligned=cv2.warpAffine(rgb,transform,(112,112),flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0))
    # Already RGB. Reference normalization: (x/255 - .5)/.5.
    return np.ascontiguousarray((aligned.astype(np.float32)*(2/255)-1).transpose(2,0,1)[None,...])


class FairPicker:
    def __init__(self):
        self.last={}
    def choose(self,eligible,ts):
        current={f["track_id"] for f,_ in eligible}
        self.last={i:t for i,t in self.last.items() if i in current}
        if not eligible:
            return None
        f,xy=min(eligible,key=lambda item:(self.last.get(item[0]["track_id"],-1),item[0]["track_id"]))
        self.last[f["track_id"]]=ts
        return f,xy


def visible_results(results,faces,ts):
    ids={f.get("track_id") for f in faces if f.get("mesh_status")=="ok"}
    return {k:v for k,v in results.items() if k in ids and 0<=ts-v["sensor_ns"]<=MAX_AGE_NS}


def publish(target,seq,ts,state,results,error=None,counts=None):
    target.put(seq,ts,encode_json(dict(state=state,model="MobileFaceNet",
                    labels=LABELS,results=results,error=error,counts=counts)))


def expression_worker(cfg,stop,main,predictions,target,stats):
    """Owns one CPU DNN, samples one exact frame ROI at a time, no backlog."""
    try:
        cv2=configure_opencv(1)
        verify_model(cfg.expression_model)
        net=cv2.dnn.readNetFromONNX(cfg.expression_model)
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    except Exception as exc:
        print("Expression experiment disabled:",exc,flush=True)
        publish(target,1,0,"error",{},str(exc)[:240])
        while not stop.wait(.25):stats.touch()
        return
    seq_out=0;last=0;next_time=0.;results={};picker=FairPicker()
    mode=cfg.expression_score_mode
    counts=dict(eligible=0,attempts=0,classified=0,expired=0,alignment_rejected=0)
    w,h=cfg.width,cfg.height
    try:
        while not stop.is_set():
            stats.touch()
            now=time.monotonic()
            if now<next_time:
                stop.wait(min(.05,next_time-now));continue
            frame=predictions.get(last)
            if frame is None:
                stop.wait(.02);continue
            seq,ts,payload=frame;last=seq
            data=json.loads(payload)
            if data.get("frame_id")!=seq or data.get("sensor_ns")!=ts:
                continue
            faces=data.get("faces",[])
            fresh=visible_results(results,faces,ts)
            results=fresh
            next_time=now+1/cfg.expression_fps
            eligible=[]
            for f in faces:
                if not isinstance(f.get("track_id"),int):continue
                xy=points_for_face(f,w,h,cfg.expression_min_px)
                if xy is not None:eligible.append((f,xy))
            counts["eligible"]=len(eligible)
            chosen=picker.choose(eligible,ts)
            if chosen is None:
                seq_out+=1;publish(target,seq_out,ts,"running",results,counts=counts)
                continue
            # Rate is total attempts per second (not per face). No queue.
            counts["attempts"]+=1
            f,xy=chosen
            start=time.monotonic()
            roi=square_roi(f["box"],w,h,1.60,align=True)
            crops=main.read_exact(seq,ts,lambda buf:copy_yuv_crops(buf,w,h,[roi]))
            if crops is None or crops[0] is None:
                counts["expired"]+=1
                seq_out+=1;publish(target,seq_out,ts,"running",results,counts=counts)
                continue
            blob=prepare_input(cv2,crops[0],roi,xy)
            if blob is None:
                counts["alignment_rejected"]+=1
                results.pop(f["track_id"],None)
                seq_out+=1;publish(target,seq_out,ts,"running",results,counts=counts)
                continue
            net.setInput(blob,"data")
            output=net.forward("label")
            scores,actual_mode=normalize_scores(output,mode)
            if mode=="auto":mode=actual_mode
            results[f["track_id"]]=dict(frame_id=seq,sensor_ns=ts,scores=scores,score_mode=actual_mode)
            counts["classified"]+=1
            seq_out+=1;publish(target,seq_out,ts,"running",results,counts=counts)
            stats.update(elapsed=time.monotonic()-start)
    except Exception as exc:
        print("Expression experiment stopped:",exc,flush=True)
        stats.update(failed=1)
        seq_out+=1;publish(target,seq_out,0,"error",{},str(exc)[:240],counts)
        while not stop.wait(.25):stats.touch()
