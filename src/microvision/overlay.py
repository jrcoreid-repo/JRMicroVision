"""Compact scientific video HUD. Pillow typography + OpenCV geometry."""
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
DIM=(175,190,203)
PANEL=(13,22,33,223)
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
    thick=max(1,round(scale*1.35));rad=max(1,round(scale*1.8))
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

def fit_text(draw,x,y,value,size,max_width,color=WHITE,bold=False,right=False):
    """Shrink a label before truncating; never draw into a neighboring cell."""
    value=str(value);size=max(8,int(size));floor=max(8,int(size*.8))
    if max_width<=0:return
    while size>floor and text_width(value,size,bold)>max_width:size-=1
    if text_width(value,size,bold)>max_width:
        while value and text_width(value+"…",size,bold)>max_width:value=value[:-1]
        value=value+"…" if value else ""
    if value:
        if right:right_txt(draw,x,y,value,size,color,bold)
        else:txt(draw,(x,y),value,size,color,bold)

def corner_box(im,box,color,scale,ratio=.15):
    x1,y1,x2,y2=map(round,box)
    length=max(2,round(min(x2-x1,y2-y1)*ratio));thick=max(1,round(scale*1.5))
    for x,y,dx,dy in ((x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)):
        cv2.line(im,(x,y),(x+dx*length,y),color,thick,cv2.LINE_AA)
        cv2.line(im,(x,y),(x,y+dy*length),color,thick,cv2.LINE_AA)

def layout(w,h,n,face_mode,activity,geometry):
    """Coordinates in pixels, shared by scene tags and every dock card."""
    n=max(1,n)
    cols=min(n,2 if w/h<1.25 and n>2 else 4)
    rows=(n+cols-1)//cols
    logical_card=89 if not face_mode else 136+(31 if activity else 0)+(68 if geometry else 0)
    # Keep the dock below ~45% of the image even on portrait / short video.
    # Width scales with the number of columns, not full-frame upscaling alone.
    sc=min(2.,w/(320*cols),h*.45/(rows*logical_card+10*(rows+1)))
    sc=max(.1,sc)
    P=lambda n:max(1,round(n*sc))
    pad=P(10);gap=P(7);header=P(43);card_h=P(logical_card)
    dock_y=h-pad-rows*card_h-(rows-1)*gap
    cw=(w-2*pad-(cols-1)*gap)/cols
    return sc,pad,gap,header,card_h,dock_y,cw,cols

def sparkline(d,values,frames,x,y,w,h,ymax,color,P):
    for f in (0,.5,1):
        yy=y+f*h;d.line((x,yy,x+w,yy),fill=(86,110,132,69),width=1)
    prev=None
    for i,v in enumerate(values):
        if v is None or not np.isfinite(v):
            prev=None
            continue
        pt=(x+(frames-len(values)+i)/max(frames-1,1)*w,y+(1-min(max(v,0)/ymax,1))*h)
        if prev is not None:d.line((prev,pt),fill=color+(255,),width=P(1.5))
        else:d.point(pt,fill=color+(255,))
        prev=pt

def signed_bar(d,x,y,w,h,value,limit,color,signed=False):
    d.rounded_rectangle((x,y,x+w,y+h),radius=max(1,h//2),fill=(49,66,82,230))
    mid=x+w/2 if signed else x
    if signed:d.line((mid,y,mid,y+h),fill=(158,180,192,170),width=1)
    if value is None or not np.isfinite(value):return
    frac=np.clip(value/limit,-1 if signed else 0,1)
    end=mid+frac*(w/2 if signed else w)
    if abs(end-mid)>=1:
        d.rounded_rectangle((min(mid,end),y,max(mid,end),y+h),radius=max(1,h//2),fill=color+(255,))

def tag_position(box,tw,th,w,top,bottom,pad,occupied,gap):
    """Anchor chips near their boxes without clamping them to a distant dock."""
    x1,y1,x2,y2=map(round,box)
    if y2<=top or y1>=bottom or bottom-top<th:return None
    for x,y in ((x1,y1-th-gap),(x1,y1+gap),(x2-tw,y1+gap),(x2+gap,y1),(x1-tw-gap,y1)):
        x=max(pad,min(x,w-pad-tw));y=max(top,y)
        if y+th>bottom or y>y2:continue
        rect=(x,y,x+tw,y+th)
        if all(rect[2]+gap<=a or rect[0]>=c+gap or rect[3]+gap<=b or rect[1]>=e+gap for a,b,c,e in occupied):
            occupied.append(rect);return rect
    return None

def composite_regions(im,hud,regions):
    """Alpha blend only disjoint regions where HUD pixels were written."""
    h,w=im.shape[:2]
    for x1,y1,x2,y2 in regions:
        x1=max(0,int(x1));y1=max(0,int(y1));x2=min(w,int(x2));y2=min(h,int(y2))
        if x2<=x1 or y2<=y1:continue
        base=Image.fromarray(cv2.cvtColor(im[y1:y2,x1:x2],cv2.COLOR_BGR2RGB)).convert("RGBA")
        rendered=Image.alpha_composite(base,hud.crop((x1,y1,x2,y2))).convert("RGB")
        im[y1:y2,x1:x2]=cv2.cvtColor(np.asarray(rendered),cv2.COLOR_RGB2BGR)
    return im

def draw_hud(frame,tracks,individual,timestamp,fps_src,processing_fps,infer_ms,model,threshold,
             show_face=False,heads=None,detected_total=None,focus_limit=4,telemetry=None,loop_cost=None,slot_ids=None,faces=None,face_mode=False,face_ms=None,quality=None,render_tracks=None,render_faces=None,visual=None,activity=None,person_tracks=None,person_detect_ms=None,selected_pose_ms=None,person_candidates=None,focus_initializing=False,geometry=None):
    im=frame.copy()
    h,w=im.shape[:2]; heads=heads or {};telemetry=telemetry or {};faces=faces or {}
    tracks_by_id={t.id:t for t in tracks}
    person_first=person_tracks is not None
    persons_by_id={t.id:t for t in person_tracks or []}
    render_tracks=tracks if render_tracks is None else render_tracks
    render_faces=faces if render_faces is None else render_faces
    body_hold=visual.body_hold if visual else {};face_hold=visual.face_hold if visual else {}
    if slot_ids is None:slot_ids=[t.id for t in tracks[:4]]
    shown=list(slot_ids[:4]);shown += [None]*max(0,min(focus_limit or 4,4)-len(shown))
    sc,pad,gap,header_h,card_h,dock_y,cw,cols=layout(w,h,len(shown),face_mode,activity is not None,geometry is not None)
    P=lambda n:max(1,round(n*sc));F=lambda n:max(8,round(n*sc))
    color_map={id_:COLORS[j%len(COLORS)] for j,id_ in enumerate(shown) if id_ is not None}
    for t in render_tracks:
        draw_skeleton(im,t,threshold,sc,show_face and not face_mode,None if face_mode else heads.get(t.id),color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)]))
    for id_,obs in render_faces.items():
        if face_mode and obs is not None:
            color=color_map.get(id_,COLORS[(id_-1)%len(COLORS)])[::-1]
            corner_box(im,obs.box,color,sc,.19)
            for pt,score in zip(obs.points,obs.scores):
                if score>0 and np.isfinite(pt).all():cv2.circle(im,tuple(np.rint(pt).astype(int)),1,color,-1,cv2.LINE_AA)
    for d,id_ in person_candidates or []:
        x1,y1,x2,y2=map(round,d.box)
        cv2.rectangle(im,(x1,y1),(x2-1,y2-1),(132,132,132),1,cv2.LINE_AA)
    for t in person_tracks or []:
        corner_box(im,t.detection.box,color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)])[::-1],sc)
    for id_,(age,t) in body_hold.items():
        draw_skeleton(im,t,threshold,sc,False,None,(118,130,145))
    # No held face landmarks are drawn on current pixels.
    for id_,(age,f) in face_hold.items():
        if id_ in tracks_by_id or id_ in persons_by_id:
            corner_box(im,f.box,(112,129,142),sc,.12)

    hud=Image.new("RGBA",(w,h),(0,0,0,0));d=ImageDraw.Draw(hud)
    panel(d,(pad,pad,w-pad,pad+header_h),P(9),(12,21,31,224))
    brand=min(P(188),round((w-2*pad)*.30)); inset=P(10)
    # Compact title and status, distinct from device metrics.
    fit_text(d,pad+inset,pad+P(5),"MICROVISION",F(15),brand-P(62),WHITE,True)
    fit_text(d,pad+brand-P(8),pad+P(8),"v"+__version__,F(9),P(48),DIM,right=True)
    model_name="PERSON-FIRST" if person_first else {"wholebody":"RTMW","rtmpose":"RTMPOSE"}.get(model,model.upper())
    if model=="rtmo" and quality:model_name+={"lightweight":"-S","balanced":"-M","performance":"-L"}.get(quality,"")
    live=len(persons_by_id) if person_first else len(tracks)
    fit_text(d,pad+inset,pad+P(24),f"{model_name} · {live}/{len(shown)} · {timestamp:05.1f}s",F(9.5),brand-2*inset,DIM)
    vram,total=telemetry.get("vram_used_mib"),telemetry.get("vram_total_mib")
    rss,gpu=telemetry.get("process_rss_mib"),telemetry.get("gpu_util_pct")
    power,cpu,temp=telemetry.get("gpu_power_w"),telemetry.get("process_cpu_cores"),telemetry.get("gpu_temp_c")
    entries=[("FPS / SOURCE",f"{processing_fps:.1f} / {fps_src:.0f}" if processing_fps else f"N/A / {fps_src:.0f}",COLORS[0]),
             ("GPU",fmt(gpu,"{:.0f}%"),WHITE),
             ("VRAM",f"{vram/1024:.1f}/{total/1024:.0f} GiB" if vram is not None and total else "N/A",WHITE),
             ("RAM",fmt(rss/1024 if rss is not None else None,"{:.2f} GiB"),WHITE),
             ("CPU",fmt(cpu,"{:.1f} cores"),WHITE),
             ("POWER / TEMP",f"{fmt(power,'{:.0f}W')} / {fmt(temp,'{:.0f}°C')}",WHITE)]
    if person_first:entries.extend([("PERSON",fmt(person_detect_ms,"{:.1f} ms"),WHITE),("POSE",fmt(selected_pose_ms,"{:.1f} ms"),WHITE)])
    else:entries.append(("INFERENCE",fmt(infer_ms,"{:.1f} ms"),WHITE))
    if face_mode:entries.append(("FACE",fmt(face_ms,"{:.1f} ms"),WHITE))
    avail=w-2*pad-brand
    # On narrow video, prioritize FPS + essential GPU memory/compute readouts.
    max_cols=max(1,int(avail/max(P(87),55)))
    if max_cols<len(entries):
        keep=[0,1,2,3]+([len(entries)-1] if face_mode else [])+[4,5]+list(range(6,len(entries)))
        entries=[entries[i] for i in dict.fromkeys(keep)][:max_cols]
    colw=avail/max(1,len(entries))
    for i,(label,value,color) in enumerate(entries):
        x=pad+brand+i*colw
        d.line((x,pad+P(9),x,pad+header_h-P(9)),fill=(104,132,150,75),width=1)
        fit_text(d,x+inset,pad+P(5),label,F(9.5),colw-2*inset,DIM,True)
        fit_text(d,x+inset,pad+P(20),value,F(14),colw-2*inset,color,True)
    scene_top=pad+header_h+gap
    if focus_initializing or model=="SMOKE":
        label="Selecting subject slots" if focus_initializing else ""
        if model=="SMOKE":label=("SYNTHETIC TEST · NOT AI"+("  /  "+label if label else ""))
        bw=min(w-2*pad,text_width(label,F(11),True)+2*inset)
        d.rounded_rectangle((pad,scene_top,pad+bw,scene_top+P(21)),radius=P(5),fill=(19,29,39,232))
        fit_text(d,pad+inset,scene_top+P(3),label,F(11),bw-2*inset,(255,195,129) if model=="SMOKE" else WHITE,True)
        scene_top+=P(24)
    # Tags use feasible positions attached to their boxes, not their old clamped
    # location at the footer. Low-priority candidate tags cannot cover live tags.
    occupied=[]
    tagged=list(person_tracks) if person_first else list(render_tracks)
    tagged += [v[1] for k,v in body_hold.items() if k not in persons_by_id and k not in tracks_by_id]
    for t in tagged:
        held=t.id in body_hold and t.id not in persons_by_id and t.id not in tracks_by_id
        color=DIM if held else color_map.get(t.id,COLORS[(t.id-1)%len(COLORS)])
        label=f"ID {t.id:03d}"+(" · HOLD" if held else "")
        if person_first and not held and t.detection.confidence is not None:label+=f" · {t.detection.confidence:.0%}"
        tw=min(w-2*pad,round(text_width(label,F(11),True)+2*P(8)));th=P(21)
        rect=tag_position(t.detection.box,tw,th,w,scene_top,dock_y-gap,pad,occupied,P(3))
        if rect:
            x,y,_,_=rect;d.rounded_rectangle(rect,radius=P(5),fill=(12,23,34,235),outline=color+(190,),width=1)
            fit_text(d,x+P(8),y+P(3),label,F(11),tw-2*P(8),color,True)
    for candidate,id_ in person_candidates or []:
        if candidate.confidence is None:continue
        x1,y1,x2,y2=map(round,candidate.box);size=100*(x2-x1)*(y2-y1)/(w*h)
        label=f"#{id_ or '-'} · {candidate.confidence:.0%} · {size:.1f}%"
        tw=min(w-2*pad,round(text_width(label,F(9),False)+2*P(5)));th=P(16)
        rect=tag_position(candidate.box,tw,th,w,scene_top,dock_y-gap,pad,occupied,P(2))
        if rect:
            x,y,_,_=rect;d.rounded_rectangle(rect,radius=P(4),fill=(22,30,38,215))
            fit_text(d,x+P(5),y+P(2),label,F(9),tw-2*P(5),DIM)
    for id_,(age,f) in face_hold.items():
        if id_ in tracks_by_id or id_ in persons_by_id:
            label="LAST FACE"
            tw=round(text_width(label,F(9),True)+2*P(4))
            rect=tag_position(f.box,tw,P(15),w,scene_top,dock_y-gap,pad,occupied,P(2))
            if rect:
                d.rounded_rectangle(rect,radius=P(3),fill=(27,34,43,220))
                fit_text(d,rect[0]+P(4),rect[1]+P(2),label,F(9),tw-2*P(4),DIM,True)

    histories={id_:individual.get(id_) for id_ in shown if id_ is not None}
    ymax=max(.6,max((v for values in histories.values() for v in values if v is not None and np.isfinite(v)),default=.6))
    for j,id_ in enumerate(shown):
        t=tracks_by_id.get(id_);obs=faces.get(id_)
        x0=pad+(j%cols)*(cw+gap);x1=x0+cw
        y0=dock_y+(j//cols)*(card_h+gap);y1=y0+card_h
        color=COLORS[j%len(COLORS)]
        panel(d,(x0,y0,x1,y1),P(11),PANEL)
        a=x0+inset;b=x1-inset;iw=b-a
        # Single slot accent and explicit status. No decorative rankings.
        d.rounded_rectangle((a,y0+P(10),a+P(4),y0+P(25)),radius=P(2),fill=color+(240,))
        name=f"S{j+1:02d} · ID {id_:03d}" if id_ is not None else f"S{j+1:02d} · WAITING"
        fit_text(d,a+P(10),y0+P(7),name,F(14),iw*.57-P(10),WHITE,True)
        if id_ is None:status="WAITING";status_col=DIM
        elif person_first and id_ not in persons_by_id:status="BOX LOST";status_col=(247,190,117)
        elif t is not None or id_ in persons_by_id:status="TRACKED";status_col=color
        elif id_ in body_hold:status="POSE HOLD";status_col=(247,190,117)
        else:status="NO POSE";status_col=DIM
        sw=min(iw*.41,text_width(status,F(10),True)+P(14))
        d.rounded_rectangle((b-sw,y0+P(7),b,y0+P(25)),radius=P(5),fill=tuple(round(.16*v+.84*bg) for v,bg in zip(status_col,(15,25,36)))+(240,))
        fit_text(d,b-P(6),y0+P(9),status,F(10),sw-P(10),status_col,True,right=True)
        d.line((a,y0+P(30),b,y0+P(30)),fill=(107,134,153,74),width=1)
        visible_n=sum(visible(t.detection.points,t.detection.scores,i,threshold) for i in range(17)) if t is not None else None
        pose_value=f"{visible_n}/17 · {t.detection.confidence:.0%}" if t is not None else ("HOLD · N/A" if id_ in body_hold else "N/A")
        if face_mode:
            pw,ph=min(P(80),round(iw*.34)),P(65)
            px,py=round(a),round(y0+P(36))
            if obs is not None:
                tile=face_preview(frame,render_faces.get(id_,obs),pw,ph,color)
                if tile is not None:
                    hud.paste(tile,(px,py))
                    if visual:visual.face_tiles[id_]=tile
            elif id_ in face_hold and visual and id_ in visual.face_tiles:
                tile=visual.face_tiles[id_]
                hud.paste(tile if tile.size==(pw,ph) else tile.resize((pw,ph)),(px,py))
                d.rectangle((px,py+ph-P(15),px+pw,py+ph),fill=(13,22,33,245))
                fit_text(d,px+P(4),py+ph-P(14),f"HOLD {face_hold[id_][0]/fps_src:.2f}s",F(9),pw-P(8),(247,190,117),True)
            else:
                d.rounded_rectangle((px,py,px+pw,py+ph),radius=P(5),fill=(22,33,45,220))
                fit_text(d,px+P(5),py+ph/2-P(6),"NO FACE",F(10),pw-P(10),DIM,True)
            d.rounded_rectangle((px,py,px+pw,py+ph),radius=P(5),outline=color+(100,),width=1)
            tx=px+pw+P(9);tw=b-tx
            cnt=f"{obs.count}/106" if obs is not None else "N/A"
            fit_text(d,tx,py,"Landmarks",F(10),tw*.58,DIM,True)
            fit_text(d,b,py,cnt,F(12),tw*.42,WHITE if obs else DIM,True,right=True)
            fit_text(d,tx,py+P(17),"Body pose",F(10),tw*.45,DIM,True)
            fit_text(d,b,py+P(16),pose_value,F(11),tw*.55,WHITE if t else DIM,True,right=True)
            angles=[fmt(getattr(obs,k) if obs else None,"{:+.0f}°") for k in ("yaw","pitch","roll")]
            for k,(label,value) in enumerate(zip(("Yaw est.","Pitch est.","Roll 2D"),angles)):
                cell=tw/3;xx=tx+k*cell
                fit_text(d,xx,py+P(34),label,F(9),cell-P(3),DIM,True)
                fit_text(d,xx,py+P(47),value,F(12),cell-P(3),WHITE if value!="N/A" else DIM,True)
            motion_y=y0+P(105)
        else:
            fit_text(d,a,y0+P(36),"POSE "+pose_value,F(11),iw*.54,DIM)
            head=heads.get(id_) if t is not None else None
            roll=head.get("roll") if head is not None else None
            fit_text(d,b,y0+P(36),"ROLL "+fmt(roll,"{:+.0f}°"),F(11),iw*.45,DIM,right=True)
            if show_face:
                face=sum(visible(t.detection.points,t.detection.scores,k,threshold) for k in range(23,91)) if t is not None and len(t.detection.scores)>=91 else None
                fit_text(d,a,y0+P(49),f"FACE {face}/68" if face is not None else "FACE N/A",F(9),iw*.45,DIM)
            motion_y=y0+P(59 if show_face else 52)
        # Keep the timeline gaps. Only current valid motion gets a value.
        gx=a+iw*.44;gw=b-gx;gh=P(15 if face_mode else 19)
        fit_text(d,a,motion_y,"Body motion",F(10),iw*.42,DIM,True)
        fit_text(d,a,motion_y+P(11),fmt(t.motion if t else None,"{:.2f}"),F(13),iw*.40,color if t and t.motion is not None else DIM,True)
        sparkline(d,histories.get(id_,[]),individual.frames,gx,motion_y,gw,gh,ymax,color,P)
        fit_text(d,b,motion_y+gh+P(1),f"{individual.frames/fps_src:.0f}s · 0–{ymax:.1f} rel/s",F(8),gw,DIM,right=True)
        cursor=y0+P(132)
        if face_mode and activity is not None:
            from .facial_activity import BAR_MAX_PCT
            value=activity.values.get(id_);reason=activity.reasons.get(id_,"WAITING")
            fit_text(d,a,cursor,"Face motion (% width)",F(10),iw*.58,DIM,True)
            fit_text(d,b,cursor,fmt(value,"{:.1f}%"),F(11),iw*.39,color if value is not None else DIM,True,right=True)
            signed_bar(d,a,cursor+P(14),iw,P(5),value,BAR_MAX_PCT,color)
            # Bar scale is face-width percent, not a score.
            if value is None:fit_text(d,a,cursor+P(20),reason,F(8),iw,DIM)
            cursor+=P(29)
        if face_mode and geometry is not None:
            from .facial_geometry import METRICS,DISPLAY_MAX
            d.line((a,cursor,b,cursor),fill=(107,134,153,74),width=1)
            fit_text(d,a,cursor+P(3),"Face geometry",F(11),iw*.60,WHITE,True)
            fit_text(d,b,cursor+P(3),"% eye dist.",F(10),iw*.39,DIM,right=True)
            values=geometry.values.get(id_,{});reason=geometry.reasons.get(id_,"WAITING")
            labels=("Lip lift","Mouth gap","Brow up Δ","Brows in Δ")
            half=(iw-P(10))/2
            for k,(key,label,maxv) in enumerate(zip(METRICS,labels,DISPLAY_MAX)):
                xx=a+(half+P(10))*(k%2);yy=cursor+P(17)+P(19)*(k//2)
                value=values.get(key);signed=key!="mouth_gap"
                fit_text(d,xx,yy,label,F(10),half*.58,DIM,True)
                fit_text(d,xx+half,yy,fmt(value,"{:+.1f}" if signed else "{:.1f}"),F(10),half*.42,color if value is not None else DIM,True,right=True)
                signed_bar(d,xx,yy+P(12),half,P(4),value,maxv,color,signed)
            if reason!="OBSERVED":fit_text(d,a,cursor+P(55),reason,F(8),iw,DIM)
    # Header/banner, four-card dock and nonoverlapping tag chips are disjoint.
    # Pillow draws inclusive endpoints: include one extra pixel for tag edges.
    regions=[(0,0,w,h)] if scene_top>=dock_y else [(0,0,w,scene_top),(0,dock_y,w,h)]+[(a,b,c+1,e+1) for a,b,c,e in occupied]
    return composite_regions(im,hud,regions)
