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

@lru_cache(maxsize=4096)
def text_mask(value,size,bold):
    f=font(size,bold)
    l,t,r,b=f.getbbox(value)
    mask=Image.new("L",(max(1,r-l),max(1,b-t)),0)
    ImageDraw.Draw(mask).text((-l,-t),value,font=f,fill=255)
    return mask,l,t

@lru_cache(maxsize=4096)
def text_width(value,size,bold):
    return font(size,bold).getlength(value)

def txt(draw,pos,value,size,color=WHITE,bold=False):
    # Cache rasterized glyphs/labels rather than laying out identical text
    # for every frame. Draw at the original glyph origin/anchor.
    x,y=map(round,pos)
    mask,l,t=text_mask(str(value),size,bold)
    draw.bitmap((x+l,y+t),mask,fill=color+(255,) if len(color)==3 else color)

def right_txt(draw,right,y,value,size,color=WHITE,bold=False):
    value=str(value)
    width=text_width(value,size,bold)
    txt(draw,(right-width,y),value,size,color,bold)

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

def face_preview(frame,face,w,h,color):
    """A fresh in-memory crop with landmarks, never a separately saved image."""
    x1,y1,x2,y2=face.box
    pad=.12*max(x2-x1,y2-y1)
    x1=max(0,int(x1-pad));y1=max(0,int(y1-pad))
    x2=min(frame.shape[1],int(x2+pad));y2=min(frame.shape[0],int(y2+pad))
    crop=frame[y1:y2,x1:x2]
    if crop.size==0:return None
    scale=min(w/crop.shape[1],h/crop.shape[0])
    nw,nh=max(1,round(crop.shape[1]*scale)),max(1,round(crop.shape[0]*scale))
    tile=np.full((h,w,3),(24,18,12),dtype=np.uint8)
    dx,dy=(w-nw)//2,(h-nh)//2
    tile[dy:dy+nh,dx:dx+nw]=cv2.resize(crop,(nw,nh),interpolation=cv2.INTER_LINEAR)
    for pt,score in zip(face.points,face.scores):
        if score<=0 or not np.isfinite(pt).all():continue
        a,b=np.rint((pt-np.array([x1,y1]))*scale+[dx,dy]).astype(int)
        if 0<=a<w and 0<=b<h:cv2.circle(tile,(int(a),int(b)),1,color[::-1],-1,cv2.LINE_AA)
    return Image.fromarray(cv2.cvtColor(tile,cv2.COLOR_BGR2RGB)).convert("RGBA")

def draw_hud(frame,tracks,individual,timestamp,fps_src,processing_fps,infer_ms,model,threshold,
             show_face=False,heads=None,detected_total=None,focus_limit=4,telemetry=None,loop_cost=None,slot_ids=None,faces=None,face_mode=False,face_ms=None,quality=None,render_tracks=None,render_faces=None,visual=None,activity=None,person_tracks=None,person_detect_ms=None,selected_pose_ms=None,person_candidates=None,focus_initializing=False,geometry=None):
    im=frame.copy()
    h,w=im.shape[:2]; heads=heads or {}; telemetry=telemetry or {}; faces=faces or {}
    sc=max(.52,min(1.75,w/1280)); P=lambda n:max(1,round(n*sc))
    pad=P(12);gap=P(8); header_h=P(48); base_card_h=202 if face_mode and activity is not None else (166 if face_mode else 120); card_h=P(base_card_h+(79 if face_mode and geometry is not None else 0))
    tracks_by_id={t.id:t for t in tracks}
    person_first=person_tracks is not None
    persons_by_id={t.id:t for t in person_tracks or []}
    render_tracks=tracks if render_tracks is None else render_tracks
    render_faces=faces if render_faces is None else render_faces
    body_hold=visual.body_hold if visual else {}
    face_hold=visual.face_hold if visual else {}
    if slot_ids is None:
        slot_ids=[t.id for t in tracks[:4]]
    shown=list(slot_ids[:4])
    shown += [None]*(min(focus_limit or 4,4)-len(shown))
    color_map={id_:COLORS[j%len(COLORS)] for j,id_ in enumerate(shown) if id_ is not None}
    for t in render_tracks:
        draw_skeleton(im,t,threshold,sc,show_face and not face_mode,None if face_mode else heads.get(t.id),color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)]))
    for id_,obs in render_faces.items():
        if face_mode and obs is not None:
            col=color_map.get(id_,COLORS[(id_-1)%len(COLORS)])[::-1]
            x1,y1,x2,y2=obs.box
            cv2.rectangle(im,(x1,y1),(x2-1,y2-1),col,max(1,P(1)),cv2.LINE_AA)
            for pt,score in zip(obs.points,obs.scores):
                if score>0 and np.isfinite(pt).all():
                    cv2.circle(im,tuple(np.rint(pt).astype(int)),1,col,-1,cv2.LINE_AA)
    for candidate,id_ in person_candidates or []:
        x1,y1,x2,y2=map(round,candidate.box)
        cv2.rectangle(im,(x1,y1),(x2-1,y2-1),(145,145,145),1,cv2.LINE_AA)
    for t in person_tracks or []:
        x1,y1,x2,y2=map(round,t.detection.box)
        c=color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)])[::-1]
        l=max(3,round(min(x2-x1,y2-y1)*.18)); thick=max(1,P(2))
        for x,y,dx,dy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
            cv2.line(im,(x,y),(x+dx*l,y),c,thick,cv2.LINE_AA)
            cv2.line(im,(x,y),(x,y+dy*l),c,thick,cv2.LINE_AA)
    for id_,(age,t) in body_hold.items():
        draw_skeleton(im,t,threshold,sc,False,None,(118,130,145))
    # Last face box only (no stale points on the current scene).
    for id_,(age,f) in face_hold.items():
        if id_ not in tracks_by_id and id_ not in persons_by_id:continue
        x1,y1,x2,y2=f.box
        col=(110,120,132)
        for x in range(x1,x2,8):
            cv2.line(im,(x,y1),(min(x+4,x2),y1),col,1)
            cv2.line(im,(x,y2),(min(x+4,x2),y2),col,1)
        for y in range(y1,y2,8):
            cv2.line(im,(x1,y),(x1,min(y+4,y2)),col,1)
            cv2.line(im,(x2,y),(x2,min(y+4,y2)),col,1)
    hud=Image.new("RGBA",(w,h),(0,0,0,0));d=ImageDraw.Draw(hud)
    # Slim hardware strip: keep scene and per-subject cards visually dominant.
    panel(d,(pad,pad,w-pad,pad+header_h),P(9),(10,19,30,218))
    left=P(208)
    txt(d,(pad+P(12),pad+P(6)),"JR-CORE / MICROVISION",P(13),WHITE,True)
    model_name={"wholebody":"RTMW","rtmpose":"RTMPOSE"}.get(model,model.upper())
    if model=="rtmo" and quality:
        model_name+={"lightweight":"-S","balanced":"-M","performance":"-L"}.get(quality,"")
    if person_first:model_name="PERSON-FIRST"
    detected_total=len(tracks) if detected_total is None else detected_total
    txt(d,(pad+P(12),pad+P(26)),f"v{__version__}  |  {model_name}  |  {len(persons_by_id) if person_first else len(tracks)}/{focus_limit or detected_total}  |  {timestamp:05.1f}s",P(10),DIM)
    vram=telemetry.get("vram_used_mib");total=telemetry.get("vram_total_mib")
    rss=telemetry.get("process_rss_mib");gpu=telemetry.get("gpu_util_pct")
    power=telemetry.get("gpu_power_w");cpu=telemetry.get("process_cpu_cores")
    temp=telemetry.get("gpu_temp_c")
    entries=[
        ("FPS / SOURCE",f"{processing_fps:.1f} / {fps_src:.0f}" if processing_fps else f"N/A / {fps_src:.0f}",COLORS[0]),
        ("BODY INFER",fmt(infer_ms,"{:.1f} ms"),WHITE),
        ("GPU LOAD",fmt(gpu,"{:.0f}%"),WHITE),
        ("VRAM",f"{vram/1024:.1f}/{total/1024:.0f} GiB" if vram is not None and total else "N/A",WHITE),
        ("RAM",fmt(rss/1024 if rss is not None else None,"{:.2f} GiB"),WHITE),
        ("CPU",fmt(cpu,"{:.1f} cores"),WHITE),
        ("POWER / TEMP",f"{fmt(power,'{:.0f}W')} / {fmt(temp,'{:.0f}°C')}",WHITE)]
    if person_first:entries[1:2]=[("PERSON DET",fmt(person_detect_ms,"{:.1f} ms"),WHITE),("POSE CROP",fmt(selected_pose_ms,"{:.1f} ms"),WHITE)]
    if face_mode:entries.insert(3 if person_first else 2,("FACE STAGE",fmt(face_ms,"{:.1f} ms"),WHITE))
    avail=w-2*pad-left-P(8)
    if avail<P(600):entries=entries[:5]
    colw=max(1,avail/len(entries))
    for i,(label,value,c) in enumerate(entries):
        x=pad+left+colw*i
        d.line([(x,pad+P(8)),(x,pad+header_h-P(8))],fill=(105,128,143,60),width=1)
        txt(d,(x+P(9),pad+P(5)),label,P(9),DIM,True)
        txt(d,(x+P(9),pad+P(21)),value,P(13),c,True)
    if focus_initializing:
        txt(d,(pad+P(12),pad+header_h+P(7)),"SELECTING FOREGROUND SUBJECTS",P(12),COLORS[0],True)
    for candidate,id_ in person_candidates or []:
        x1,y1,x2,y2=map(round,candidate.box)
        size_pct=100*(x2-x1)*(y2-y1)/(w*h)
        label=f"#{id_ or '-'}  {candidate.confidence:.0%}  |  {size_pct:.1f}%"
        tw=P(118);th=P(17)
        xx=np.clip(x1,pad,w-pad-tw);yy=np.clip(y1,pad+header_h+P(25),h-pad-card_h-th)
        if yy<pad+header_h+P(25):continue
        d.rounded_rectangle((xx,yy,xx+tw,yy+th),radius=P(3),fill=(25,32,42,205))
        txt(d,(xx+P(4),yy+P(2)),label,P(9),DIM)
    # Small ID chips in the scene: no full opaque bounding boxes or long labels.
    tagged=list(person_tracks) if person_first else list(render_tracks)
    tagged+= [v[1] for k,v in body_hold.items() if k not in persons_by_id]
    for t in tagged:
        held=t.id in body_hold and t.id not in persons_by_id
        col=(118,130,145) if held else color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)])
        x1,y1,_,_=t.detection.box
        label=f"ID {t.id:03d}  HOLD" if held else f"ID {t.id:03d}"
        scored=person_first and not held and t.detection.confidence is not None
        if scored:label+=f"  {t.detection.confidence:.0%}"
        tw=P(106 if held or scored else 64);th=P(21)
        x=np.clip(round(x1),pad,w-pad-tw)
        y=np.clip(round(y1)-th-gap,pad+header_h+gap,h-pad-card_h-th-gap)
        if y<pad+header_h+gap: continue
        d.rounded_rectangle((x,y,x+tw,y+th),radius=P(5),fill=(11,24,35,220),outline=col+(180,),width=1)
        txt(d,(x+P(6),y+P(3)),label,P(11),col,True)
    for id_,(age,f) in face_hold.items():
        if id_ in tracks_by_id or id_ in persons_by_id:
            x1,y1,_,_=f.box
            yy=round(y1)+P(3)
            if pad+header_h+gap<yy<h-pad-card_h-P(14):
                txt(d,(max(pad,round(x1)),yy),"LAST FACE",P(9),(190,194,203),True)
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
            conf_text="HOLD / N/A" if id_ in body_hold else "N/A"
        if face_mode:
            obs=faces.get(id_)
            status="POSE HOLD" if id_ in body_hold else ("NO POSE" if id_ is not None and t is None else ("WAITING" if id_ is None else ("FACE LIVE" if obs is not None and obs.count>=40 else ("LOW LM" if obs else ("FACE HOLD" if id_ in face_hold else "NO FACE")))))
            if person_first:
                if id_ is None:status="WAITING"
                elif id_ not in persons_by_id:status="BOX LOST"
                elif t is None:status="BOX LIVE"
            status_color=color if status in ("FACE LIVE","BOX LIVE") else ((245,192,105) if "HOLD" in status else DIM)
            right_txt(d,x1-P(12),y0+P(12),status,P(10),status_color,True)
            # Compact face preview; retain only an explicitly timed last observation.
            px,py=round(x0+P(12)),round(y0+P(36))
            pw,ph=P(82),P(78)
            if obs is not None:
                tile=face_preview(frame,render_faces.get(id_,obs),pw,ph,color)
                if tile is not None:
                    hud.paste(tile,(px,py))
                    if visual is not None:visual.face_tiles[id_]=tile
            elif id_ in face_hold and visual is not None and id_ in visual.face_tiles:
                tile=visual.face_tiles[id_]
                hud.paste(tile if tile.size==(pw,ph) else tile.resize((pw,ph)),(px,py))
                d.rectangle((px,py+ph-P(19),px+pw,py+ph),fill=(26,33,43,245))
                txt(d,(px+P(4),py+ph-P(16)),f"HOLD {face_hold[id_][0]/fps_src:.2f}s",P(9),(245,192,105),True)
            else:
                d.rounded_rectangle((px,py,px+pw,py+ph),radius=P(5),fill=(18,30,43,245))
                txt(d,(px+P(12),py+P(29)),"NO FACE",P(10),DIM,True)
            d.rounded_rectangle((px,py,px+pw,py+ph),radius=P(5),outline=color+(120,),width=1)
            gx=x0+P(104)
            cnt=f"{obs.count}/106" if obs is not None else "N/A"
            txt(d,(gx,y0+P(37)),f"LANDMARKS  {cnt}",P(11),WHITE,True)
            txt(d,(gx,y0+P(54)),"POSE  "+conf_text,P(11),DIM)
            yaw=fmt(obs.yaw if obs else None,"{:+.0f}°")
            pitch=fmt(obs.pitch if obs else None,"{:+.0f}°")
            roll=fmt(obs.roll if obs else None,"{:+.0f}°")
            txt(d,(gx,y0+P(73)),f"YAW {yaw}  |  PITCH {pitch}",P(11),DIM)
            txt(d,(gx,y0+P(91)),f"ROLL {roll}  |  EST.",P(10),DIM)
            d.line((x0+P(12),y0+P(118),x1-P(12),y0+P(118)),fill=(93,125,147,65),width=1)
            txt(d,(x0+P(12),y0+P(125)),"BODY MOTION",P(9),DIM,True)
            txt(d,(x0+P(12),y0+P(139)),fmt(t.motion if t else None,"{:.2f}"),P(15),color if t else DIM,True)
            gx=x0+P(117); gy=y0+P(125);gh=P(20);gw=max(P(20),x1-gx-P(12))
            if activity is not None:
                from .facial_activity import BAR_MAX_PCT
                value=activity.values.get(id_)
                reason=activity.reasons.get(id_,"WAITING")
                # Measured face geometry change, not a probability or emotion score.
                d.line((x0+P(12),y0+P(157),x1-P(12),y0+P(157)),fill=(93,125,147,80),width=1)
                txt(d,(x0+P(12),y0+P(162)),"FACIAL ACTIVITY",P(11),WHITE,True)
                right_txt(d,x1-P(12),y0+P(161),fmt(value,"{:.1f}%"),P(13),color if value is not None else DIM,True)
                bx0=x0+P(12);bx1=x1-P(12);by=y0+P(179);bh=P(6)
                d.rounded_rectangle((bx0,by,bx1,by+bh),radius=P(3),fill=(38,52,66,255))
                if value is not None and value>0:
                    end=bx0+min(value/BAR_MAX_PCT,1)*(bx1-bx0)
                    d.rounded_rectangle((bx0,by,max(bx0+1,end),by+bh),radius=P(3),fill=color+(255,))
                desc=f"0–{BAR_MAX_PCT:.0f}% WIDTH  /  {activity.window_s:.2f}s" if value is not None else reason
                txt(d,(bx0,y0+P(188)),desc,P(9),DIM)
            if geometry is not None:
                from .facial_geometry import METRICS,DISPLAY_MAX
                base=y0+P(base_card_h)
                d.line((x0+P(12),base,x1-P(12),base),fill=(93,125,147,80),width=1)
                txt(d,(x0+P(12),base+P(5)),"FACE GEOMETRY",P(10),WHITE,True)
                right_txt(d,x1-P(12),base+P(6),"% EYE DIST.",P(9),DIM)
                values=geometry.values.get(id_,{})
                flags=geometry.signals.get(id_,[])
                reason=geometry.reasons.get(id_,"WAITING")
                labels=("LIP LIFT","MOUTH GAP","BROW UP Δ","BROWS IN Δ")
                half=(cw-P(36))/2
                for k,(key,label,maxv) in enumerate(zip(METRICS,labels,DISPLAY_MAX)):
                    xx=x0+P(12)+(half+P(12))*(k%2); yy=base+P(20)+P(21)*(k//2)
                    value=values.get(key)
                    fmt_value=fmt(value,"{:+.1f}" if key!="mouth_gap" else "{:.1f}")
                    txt(d,(xx,yy),label,P(9),DIM,True)
                    right_txt(d,xx+half,yy,fmt_value,P(10),color if value is not None else DIM,True)
                    d.rounded_rectangle((xx,yy+P(13),xx+half,yy+P(17)),radius=P(2),fill=(38,52,66,255))
                    if value is not None and value>0:
                        end=xx+min(value/maxv,1)*half
                        d.rounded_rectangle((xx,yy+P(13),max(xx+1,end),yy+P(17)),radius=P(2),fill=color+(255,))
                # Flags describe measured shapes; multiple can occur together.
                short={"LIP CORNERS UP":"LIPS UP","MOUTH OPEN":"MOUTH OPEN","BROW UP":"BROW UP","BROWS IN":"BROWS IN"}
                line=" / ".join(short[v] for v in flags[:2]) if flags else ("NO FLAG" if reason=="OBSERVED" else reason)
                if len(flags)>2:line+=f" +{len(flags)-2}"
                txt(d,(x0+P(12),base+P(65)),line,P(9),color if flags else DIM,True)
                if flags and reason!="OBSERVED":right_txt(d,x1-P(12),base+P(65),reason,P(9),DIM)
        else:
            txt(d,(x0+P(12),y0+P(34)), "POSE "+conf_text,P(11),DIM)
            head=heads.get(id_) if t is not None else None
            roll=head.get("roll") if head is not None else None
            txt(d,(x0+P(12),y0+P(53)), "HEAD ROLL "+fmt(roll,"{:+.0f}°"),P(11),DIM)
            if show_face:
                face=sum(visible(t.detection.points,t.detection.scores,i,threshold) for i in range(23,91)) if t is not None and len(t.detection.scores)>=91 else None
                txt(d,(x0+P(12),y0+P(72)),f"FACE {face}/68" if face is not None else "FACE N/A",P(10),DIM)
            status="TRACKING" if t is not None else ("POSE HOLD" if id_ in body_hold else ("NO POSE" if id_ is not None else "WAITING"))
            if person_first and id_ is not None:status="BOX LIVE" if id_ in persons_by_id else "BOX LOST"
            status_color=color if t is not None or id_ in persons_by_id else ((245,192,105) if id_ is not None else DIM)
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
        txt(d,(gx,y0+P(146 if face_mode else 101)),f"{individual.frames/fps_src:.0f}s  ·  0–{ymax:.1f} rel/s",P(9),DIM)
    if model=="SMOKE":
        txt(d,(pad+P(12),pad+header_h+P(24 if focus_initializing else 5)),"SYNTHETIC TEST · NOT AI",P(14),(255,180,100),True)
    out=Image.alpha_composite(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).convert("RGBA"),hud).convert("RGB")
    return cv2.cvtColor(np.asarray(out),cv2.COLOR_RGB2BGR)
