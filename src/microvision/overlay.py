"""Inter-typography scientific HUD: per-subject cards, local hardware metrics."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import __version__

EDGES=((5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16),(0,1),(0,2),(1,3),(2,4))
# RGB palette: color is identity aid, not a score.
COLORS=((80,234,204),(109,181,255),(245,192,105),(211,149,255),(145,233,164),(255,148,157))
WHITE=(242,247,252)
DIM=(161,182,197)
PANEL=(12,22,32,220)
FONT_DIR=Path(__file__).resolve().parents[2]/"assets/fonts"

@lru_cache(maxsize=64)
def font(size,bold=False):
    size=max(8,int(size))
    name="Inter-Bold.ttf" if bold else "Inter-Regular.ttf"
    p=FONT_DIR/name
    if p.exists():
        return ImageFont.truetype(str(p),size=size)
    try:return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",size=size)
    except OSError:return ImageFont.load_default(size=size)

def txt(draw,pos,value,size,color=WHITE,bold=False):
    draw.text(tuple(map(round,pos)),str(value),font=font(size,bold),fill=color+(255,) if len(color)==3 else color)

def panel(draw,box,rad=10,fill=PANEL):
    draw.rounded_rectangle(tuple(map(round,box)),radius=rad,fill=fill,outline=(93,125,147,95),width=1)

def visible(p,s,i,th):
    return i<len(p) and s[i]>=th and np.isfinite(p[i]).all()

def fmt(value,pattern="{:.1f}",missing="N/A"):
    return missing if value is None else pattern.format(value)

def draw_skeleton(im,t,threshold,scale,show_face,head,rgb):
    d=t.detection;p,s=d.points,d.scores
    col=rgb[::-1]
    thick=max(1,round(scale*1.6));rad=max(2,round(scale*2.4))
    for a,b in EDGES:
        if visible(p,s,a,threshold) and visible(p,s,b,threshold):
            cv2.line(im,tuple(np.rint(p[a]).astype(int)),tuple(np.rint(p[b]).astype(int)),col,thick,cv2.LINE_AA)
    for i in range(min(17,len(p))):
        if visible(p,s,i,threshold):
            cv2.circle(im,tuple(np.rint(p[i]).astype(int)),rad,col,-1,cv2.LINE_AA)
    if show_face and len(p)>=91:
        for i in range(23,91):
            if visible(p,s,i,threshold):
                cv2.circle(im,tuple(np.rint(p[i]).astype(int)),1,WHITE[::-1],-1,cv2.LINE_AA)
    if head is None:return
    xy=(round(head["x"]),round(head["y"]))
    cv2.circle(im,xy,max(4,round(7*scale)),col,1,cv2.LINE_AA)

def draw_hud(frame,tracks,individual,timestamp,fps_src,processing_fps,infer_ms,model,threshold,
             show_face=False,heads=None,detected_total=None,focus_limit=4,telemetry=None,loop_cost=None,slot_ids=None):
    im=frame.copy()
    h,w=im.shape[:2]; heads=heads or {}; telemetry=telemetry or {}
    sc=max(.52,min(1.75,w/1280)); P=lambda n:max(1,round(n*sc))
    pad=P(12);gap=P(8); header_h=P(78); card_h=P(120)
    tracks_by_id={t.id:t for t in tracks}
    if slot_ids is None:
        slot_ids=[t.id for t in tracks[:4]]
    shown=list(slot_ids[:4])
    shown += [None]*(min(focus_limit or 4,4)-len(shown))
    color_map={id_:COLORS[j%len(COLORS)] for j,id_ in enumerate(shown) if id_ is not None}
    for t in tracks:
        draw_skeleton(im,t,threshold,sc,show_face,heads.get(t.id),color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)]))
    hud=Image.new("RGBA",(w,h),(0,0,0,0));d=ImageDraw.Draw(hud)
    # Metric strip: legible, transparent dark glass above the scene.
    panel(d,(pad,pad,w-pad,pad+header_h),P(12),(10,19,30,226))
    left=P(228)
    txt(d,(pad+P(13),pad+P(11)),"JR-CORE  /  MICROVISION",P(16),WHITE,True)
    model_name={"wholebody":"RTMW","rtmpose":"RTMPOSE"}.get(model,model.upper())
    detected_total=len(tracks) if detected_total is None else detected_total
    txt(d,(pad+P(13),pad+P(34)),f"v{__version__}  |  {model_name}  |  {timestamp:05.1f}s",P(11),DIM)
    txt(d,(pad+P(13),pad+P(52)),f"FOCUS {len(tracks)}/{focus_limit or detected_total}  ·  ALL {detected_total}",P(11),COLORS[0],True)
    vram=telemetry.get("vram_used_mib");total=telemetry.get("vram_total_mib")
    rss=telemetry.get("process_rss_mib");gpu=telemetry.get("gpu_util_pct")
    power=telemetry.get("gpu_power_w");cpu=telemetry.get("process_cpu_cores")
    gpu_name=telemetry.get("gpu_name")
    gpu_short=(gpu_name or "GPU").replace("NVIDIA ","").replace("GeForce ","")
    entries=[
        ("PROCESS FPS",fmt(processing_fps if processing_fps else None,"{:.1f}"),f"source {fps_src:.0f}",COLORS[0]),
        ("INFERENCE",fmt(infer_ms,"{:.1f} ms"),"backend",WHITE),
        ("GPU LOAD",fmt(gpu,"{:.0f}%"),gpu_short[:18],WHITE),
        ("VRAM",f"{vram/1024:.1f}/{total/1024:.0f} GiB" if vram is not None and total else "N/A","device",WHITE),
        ("RAM",fmt(rss/1024 if rss is not None else None,"{:.2f} GiB"),"process RSS",WHITE),
        ("CPU",fmt(cpu,"{:.1f} cores"),"process",WHITE),
        ("GPU POWER",fmt(power,"{:.0f} W"),fmt(telemetry.get("gpu_temp_c"),"{:.0f}°C"),WHITE)]
    if loop_cost is not None:entries.append(("LOOP COST",f"${loop_cost:.4f}","estimate",COLORS[0]))
    avail=w-2*pad-left-P(10)
    if avail<P(640):
        entries=entries[:5]
    colw=max(1,avail/len(entries))
    for i,(label,value,sub,c) in enumerate(entries):
        x=pad+left+colw*i
        d.line([(x,pad+P(12)),(x,pad+header_h-P(12))],fill=(105,128,143,83),width=1)
        txt(d,(x+P(10),pad+P(11)),label,P(10),DIM,True)
        txt(d,(x+P(10),pad+P(29)),value,P(16),c,True)
        txt(d,(x+P(10),pad+P(53)),sub,P(10),DIM)
    # Small ID chips in the scene: no full opaque bounding boxes or long labels.
    for t in tracks:
        col=color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)])
        x1,y1,_,_=t.detection.box
        label=f"ID {t.id:03d}"
        tw=P(64);th=P(21)
        x=np.clip(round(x1),pad,w-pad-tw)
        y=np.clip(round(y1)-th-gap,pad+header_h+gap,h-pad-card_h-th-gap)
        if y<pad+header_h+gap: continue
        d.rounded_rectangle((x,y,x+tw,y+th),radius=P(5),fill=(11,24,35,220),outline=col+(180,),width=1)
        txt(d,(x+P(6),y+P(3)),label,P(11),col,True)
    # Fixed position / width regardless of current detection count.
    n=max(1,len(shown))
    y0=h-pad-card_h
    if y0<=pad+header_h+gap:
        return cv2.cvtColor(np.asarray(Image.alpha_composite(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).convert("RGBA"),hud).convert("RGB")),cv2.COLOR_RGB2BGR)
    cw=(w-2*pad-gap*(n-1))/n
    history_values=[v for id_ in shown if id_ is not None for v in individual.get(id_) if v is not None]
    ymax=max(.6,max(history_values,default=.6))
    for j,id_ in enumerate(shown):
        t=tracks_by_id.get(id_)
        x0=pad+j*(cw+gap);x1=x0+cw
        color=COLORS[j%len(COLORS)]
        panel(d,(x0,y0,x1,h-pad),P(10))
        d.rounded_rectangle((x0+P(11),y0+P(12),x0+P(16),y0+P(28)),radius=P(2),fill=color+(255,))
        subject=f"ID {id_:03d}" if id_ is not None else "UNASSIGNED"
        txt(d,(x0+P(22),y0+P(10)),f"S{j+1:02d}  |  {subject}",P(13),WHITE,True)
        if t is not None:
            visible_n=sum(visible(t.detection.points,t.detection.scores,i,threshold) for i in range(17))
            conf_text=f"{t.detection.confidence*100:.0f}%  |  {visible_n}/17"
        else:
            conf_text="N/A"
        txt(d,(x0+P(12),y0+P(34)), "POSE "+conf_text,P(11),DIM)
        head=heads.get(id_) if t is not None else None
        roll=head.get("roll") if head is not None else None
        txt(d,(x0+P(12),y0+P(53)), "HEAD ROLL "+fmt(roll,"{:+.0f}°"),P(11),DIM)
        if show_face:
            face=sum(visible(t.detection.points,t.detection.scores,i,threshold) for i in range(23,91)) if t is not None and len(t.detection.scores)>=91 else None
            txt(d,(x0+P(12),y0+P(72)),f"FACE {face}/68" if face is not None else "FACE N/A",P(10),DIM)
        status="TRACKING" if t is not None else ("NO POSE" if id_ is not None else "WAITING")
        status_color=color if t is not None else ((245,192,105) if id_ is not None else DIM)
        txt(d,(x0+P(12),y0+P(98)),status,P(10),status_color,True)
        # Current values are N/A when no pose; past observations remain
        # visible with true time gaps. A replacement ID has its own history.
        gx=x0+cw*.54;gy=y0+P(53);gw=max(P(20),x1-gx-P(12));gh=P(44)
        txt(d,(gx,y0+P(11)),"POSE MOTION",P(10),DIM,True)
        txt(d,(gx,y0+P(27)),fmt(t.motion if t is not None else None,"{:.2f}"),P(18),color if t is not None else DIM,True)
        for f in (0,.5,1):
            yy=gy+f*gh;d.line((gx,yy,gx+gw,yy),fill=(95,121,147,90),width=1)
        vals=individual.get(id_) if id_ is not None else []
        prev=None
        for i,v in enumerate(vals):
            if v is None:
                prev=None
                continue
            point=(gx+(individual.frames-len(vals)+i)/max(individual.frames-1,1)*gw,gy+(1-min(v/ymax,1))*gh)
            if prev is not None:
                d.line((prev,point),fill=color+(255,),width=P(2))
            else:
                d.point(point,fill=color+(255,))
            prev=point
        txt(d,(gx,y0+P(101)),f"{individual.frames/fps_src:.0f}s  ·  0–{ymax:.1f} rel/s",P(9),DIM)
    if model=="SMOKE":
        txt(d,(pad+P(12),pad+header_h+P(5)),"SYNTHETIC TEST · NOT AI",P(14),(255,180,100),True)
    out=Image.alpha_composite(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).convert("RGBA"),hud).convert("RGB")
    return cv2.cvtColor(np.asarray(out),cv2.COLOR_RGB2BGR)
