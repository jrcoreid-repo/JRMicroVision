"""Transparent OpenCV video HUD (BGR); no web dashboard."""
import cv2
import numpy as np

# COCO 17-keypoint skeleton; no biometric matching.
EDGES=((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,1),(0,2),(1,3),(2,4))
COLORS=((212,235,48),(92,207,255),(255,190,103),(241,122,213),(129,233,144),(255,155,147))
FONT=cv2.FONT_HERSHEY_SIMPLEX
WHITE=(237,246,248)
DIM=(172,200,209)
DARK=(15,25,30)

def alpha_panel(im, x1,y1,x2,y2,alpha=.76,color=DARK):
    h,w=im.shape[:2]
    x1,x2=max(0,x1),min(w,x2)
    y1,y2=max(0,y1),min(h,y2)
    if x2<=x1 or y2<=y1:
        return
    roi=im[y1:y2,x1:x2]
    fill=np.full_like(roi,color)
    cv2.addWeighted(fill,alpha,roi,1-alpha,0,roi)

def text(im,s,xy,scale,color=WHITE,th=1):
    cv2.putText(im,str(s),tuple(map(int,xy)),FONT,scale,color,th,cv2.LINE_AA)

def visible(p,s,i,th):
    return i<len(p) and s[i]>=th and np.isfinite(p[i]).all()

def draw_track(im,t,th,scale,show_face=False,head=None):
    h,w=im.shape[:2]
    d=t.detection
    p,s=d.points,d.scores
    col=COLORS[(t.id-1)%len(COLORS)]
    thick=max(1,round(scale*1.4))
    rad=max(2,round(scale*2))
    for a,b in EDGES:
        if visible(p,s,a,th) and visible(p,s,b,th):
            cv2.line(im,tuple(np.rint(p[a]).astype(int)),tuple(np.rint(p[b]).astype(int)),col,thick,cv2.LINE_AA)
    for i in range(min(17,len(p))):
        if visible(p,s,i,th):
            cv2.circle(im,tuple(np.rint(p[i]).astype(int)),rad,col,-1,cv2.LINE_AA)
    if show_face and len(p)>=91:
        for i in range(23,91):
            if visible(p,s,i,th):
                cv2.circle(im,tuple(np.rint(p[i]).astype(int)),1,WHITE,-1,cv2.LINE_AA)
    x1,y1,x2,y2=np.rint(d.box).astype(int)
    x1,x2=np.clip([x1,x2],0,w-1)
    y1,y2=np.clip([y1,y2],0,h-1)
    corner=max(5,min(round(15*scale),(x2-x1)//3,(y2-y1)//3))
    for x,y,sx,sy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
        cv2.line(im,(x,y),(x+sx*corner,y),col,thick,cv2.LINE_AA)
        cv2.line(im,(x,y),(x,y+sy*corner),col,thick,cv2.LINE_AA)
    label=f"ID {t.id:03d}"
    if t.motion is not None:
        label+=f"  M {t.motion:.2f}"
    if head is not None:
        xy=(round(head["x"]),round(head["y"]))
        cv2.drawMarker(im,xy,col,cv2.MARKER_DIAMOND,max(8,round(13*scale)),1,cv2.LINE_AA)
        if head["roll"] is not None:
            label+=f"  H{head['roll']:+.0f}d"
    if show_face and len(p)>=91:
        label+=f"  F{int(np.sum(s[23:91]>=th))}"
    fs=.38*scale
    (tw,thx),_=cv2.getTextSize(label,FONT,fs,thick)
    tag_x=int(np.clip(x1,0,max(0,w-tw-12)))
    tag_y=int(np.clip(y1-thx-10,0,max(0,h-thx-10)))
    alpha_panel(im,tag_x,tag_y,tag_x+tw+12,tag_y+thx+10,.85)
    cv2.line(im,(tag_x,tag_y),(tag_x,tag_y+thx+10),col,thick)
    text(im,label,(tag_x+6,tag_y+thx+4),fs,col,thick)

def draw_hud(frame, tracks, history, timestamp, fps_src, processing_fps, infer_ms, model, threshold, show_face=False, correlation=None, pairs=0, heads=None, detected_total=None, focus_limit=0):
    im=frame.copy()
    h,w=im.shape[:2]
    sc=max(.65,min(1.5,w/1280))
    for t in tracks:
        draw_track(im,t,threshold,sc,show_face,(heads or {}).get(t.id))
    pad=max(8,round(12*sc))
    bar_h=round(70*sc)
    alpha_panel(im,0,0,w,bar_h,.80)
    cv2.line(im,(0,bar_h),(w,bar_h),COLORS[0],1)
    text(im,"JR-CORE / MICROVISION",(pad,round(23*sc)),.64*sc,WHITE, max(1,round(sc*1.6)))
    text(im,f"v0.3  |  {model.upper()}  |  OBSERVATION ONLY",(pad,round(45*sc)),.36*sc,DIM)
    detected_total=len(tracks) if detected_total is None else detected_total
    count=f"FOCUS {len(tracks):02d}/{focus_limit}" if focus_limit else f"FOCUS {len(tracks):02d}"
    right=f"{count}   |   ALL {detected_total:02d}   |   {processing_fps:.1f} FPS   |   {infer_ms:.0f} ms infer"
    fs=.44*sc
    tw=cv2.getTextSize(right,FONT,fs,1)[0][0]
    text(im,right,(max(pad,w-tw-pad),round(25*sc)),fs,COLORS[0])
    right2=f"VIDEO {timestamp:06.1f}s   /   SOURCE {fps_src:.1f} FPS"
    tw=cv2.getTextSize(right2,FONT,.34*sc,1)[0][0]
    text(im,right2,(max(pad,w-tw-pad),round(47*sc)),.34*sc,DIM)
    # A compact plot with honest unavailable samples (gaps, not zeros).
    pw=min(w-2*pad,round(350*sc))
    ph=min(h-bar_h-2*pad,round(126*sc))
    if pw<100 or ph<50:
        return im
    x0,y0=w-pw-pad,h-ph-pad
    alpha_panel(im,x0,y0,x0+pw,y0+ph,.76)
    text(im,"GROUP POSE MOTION",(x0+pad,y0+round(19*sc)),.45*sc,WHITE,1)
    vals=[v for v in history if v is not None]
    current=history[-1] if history else None
    summary="N/A" if current is None else f"{current:.2f} rel/s"
    text(im,summary,(x0+pad,y0+round(37*sc)),.38*sc,COLORS[0])
    corr_label="CORR N/A" if correlation is None else f"CORR {correlation:+.2f} ({pairs} pairs)"
    corr_scale=.34*sc
    corr_width=cv2.getTextSize(corr_label,FONT,corr_scale,1)[0][0]
    text(im,corr_label,(x0+pw-pad-corr_width,y0+round(37*sc)),corr_scale,DIM)
    graph_x=x0+pad
    graph_y=y0+round(51*sc)
    graph_w=pw-2*pad
    graph_h=ph-round(64*sc)
    if graph_h>=6:
        ymax=max(.6,max(vals,default=.6))
        for frac in (0,.5,1):
            yy=graph_y+round(frac*graph_h)
            cv2.line(im,(graph_x,yy),(graph_x+graph_w,yy),(68,80,85),1)
        prev=None
        n=len(history)
        for i,v in enumerate(history):
            if v is None:
                prev=None
                continue
            point=(graph_x+round(i/max(n-1,1)*graph_w),graph_y+round((1-min(v/ymax,1))*graph_h))
            if prev is not None:
                cv2.line(im,prev,point,COLORS[0],2,cv2.LINE_AA)
            prev=point
    return im
