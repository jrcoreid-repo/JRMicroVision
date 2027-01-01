"""Native live video widget and virtualized paint-only face cards."""
import math
from qt_compat import QtCore as C, QtGui as G, QtWidgets as W, Qt
from protocol import box, integer, number, expression_for, EXPRESSION_LABELS
from render import pen
from standby_brand import link_image
from head_pose_format import record as head_record, angles as head_angles

ACCENT="#168675";INK="#182a30";MUTED="#65767c";LINE="#dbe3e2"
BAR_COLORS=("#d96f65","#92b086","#ad91c8","#e0af52","#8da4ad","#72a7d6","#e69c75")

def text(p,rect,string,size=13,color=INK,bold=False,flags=Qt.AlignLeft|Qt.AlignVCenter):
    f=G.QFont("Segoe UI");f.setPixelSize(size);f.setBold(bold)
    p.setFont(f);p.setPen(G.QColor(color));p.drawText(rect,flags,str(string))

def fmt(value,suffix="",digits=1):
    return f"{value:.{digits}f}{suffix}" if number(value) else "—"

# These describe the video link, not physical Ethernet carrier state.
LINK_STATES={
    "waiting":("WAITING FOR jrcore-edgeAI LINK","",False),
    "connecting":("ESTABLISHING CONNECTION","",True),
    "reconnecting":("SIGNAL LOST — RECONNECTING","",True),
    "auth":("LINK AUTHORIZATION EXPIRED","Disconnect and enter a new PIN",False),
    "shutdown":("WAITING FOR jrcore-edgeAI LINK","Device shutdown requested",False),
    "check":("CHECK jrcore-edgeAI DEVICE","Shutdown status unknown",False),
    "live":("WAITING FOR jrcore-edgeAI LINK","",False),
}

class VideoWidget(W.QWidget):
    def __init__(self,on_paint):
        super().__init__();self.frame=None;self.on_paint=on_paint
        self.setMinimumHeight(140);self.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Expanding)
        self.link_state="waiting";self.logo=link_image();self.dot_phase=0;self.dot_rect=C.QRect()
        self.link_timer=C.QTimer(self);self.link_timer.setInterval(400);self.link_timer.timeout.connect(self.advance_dots)
        self.setAccessibleName(LINK_STATES[self.link_state][0])
    def set_link_state(self,state):
        if state not in LINK_STATES:raise ValueError("Unknown video link state")
        if state==self.link_state:return
        self.link_state=state;self.dot_phase=0
        if self.frame is None:
            self.setAccessibleName(LINK_STATES[state][0]);self.update()
        self.sync_link_timer()
    def sync_link_timer(self):
        animate=self.frame is None and LINK_STATES[self.link_state][2] and self.isVisible()
        if animate:
            if not self.link_timer.isActive():self.link_timer.start()
        elif self.link_timer.isActive():self.link_timer.stop()
    def advance_dots(self):
        if self.frame is not None or not LINK_STATES[self.link_state][2] or not self.isVisible():
            self.link_timer.stop();return
        self.dot_phase=(self.dot_phase+1)%3
        if self.dot_rect.isValid():self.update(self.dot_rect)
    def showEvent(self,event):
        super().showEvent(event);self.sync_link_timer()
    def hideEvent(self,event):
        self.link_timer.stop();super().hideEvent(event)
    def set_frame(self,frame):
        self.frame=frame
        name="Live camera" if frame is not None else LINK_STATES[self.link_state][0]
        if self.accessibleName()!=name:self.setAccessibleName(name)
        self.sync_link_timer();self.update()
    def draw_standby(self,p,event):
        title,subtitle,animate=LINK_STATES[self.link_state]
        w,h=self.width(),self.height()
        if w<=0 or h<=0:return
        size=min(180,w*.30,h*.32)
        font_size=15 if w>=500 else 12 if w>=300 else 10
        font=G.QFont("Segoe UI");font.setPixelSize(font_size);font.setLetterSpacing(G.QFont.AbsoluteSpacing,.7)
        while font.pixelSize()>8 and G.QFontMetricsF(font).horizontalAdvance(title)>max(1,w-16):
            font.setPixelSize(font.pixelSize()-1)
        title_h=max(12,G.QFontMetricsF(font).height()+4)
        gap=16 if h>=250 else 9
        bottom_h=17 if subtitle else 12
        logo_w=size;logo_h=size*self.logo.height()/max(1,self.logo.width())
        if logo_h>size:logo_w*=size/logo_h;logo_h=size
        block_h=logo_h+gap+title_h+7+bottom_h
        top=max(0,(h-block_h)/2)
        logo_rect=C.QRectF((w-logo_w)/2,top,logo_w,logo_h)
        title_rect=C.QRectF(4,top+logo_h+gap,max(0,w-8),title_h)
        bottom=C.QRectF(4,title_rect.bottom()+7,max(0,w-8),bottom_h)
        if event.rect().intersects(logo_rect.toAlignedRect()):
            p.setRenderHint(G.QPainter.SmoothPixmapTransform,True);p.drawImage(logo_rect,self.logo)
        if event.rect().intersects(title_rect.toAlignedRect()):
            p.setFont(font);p.setPen(G.QColor("#d0dadd"));p.drawText(title_rect,Qt.AlignCenter,title)
        self.dot_rect=bottom.toAlignedRect()
        if event.rect().intersects(self.dot_rect):
            if subtitle:
                text(p,bottom,subtitle,11,"#8ea0a8",False,Qt.AlignCenter)
            else:
                p.setPen(Qt.NoPen)
                for i in range(3):
                    p.setBrush(G.QColor("#8ed7c1" if animate and i==self.dot_phase else "#43565d"))
                    p.drawEllipse(C.QPointF(w/2+(i-1)*12,bottom.center().y()),2.5,2.5)
    def paintEvent(self,event):
        p=G.QPainter(self);p.setRenderHint(G.QPainter.Antialiasing,True)
        p.fillRect(event.rect(),G.QColor("#101b20"))
        if self.frame:
            im=self.frame.image
            scale=min(self.width()/im.width(),self.height()/im.height())
            ww=im.width()*scale;hh=im.height()*scale
            p.setRenderHint(G.QPainter.SmoothPixmapTransform,True)
            p.drawImage(C.QRectF((self.width()-ww)/2,(self.height()-hh)/2,ww,hh),im)
        else:
            self.draw_standby(p,event)
        p.end()
        if self.frame:self.on_paint(self.frame)

class FacesWidget(W.QWidget):
    """Only paints the visible region, no per-face widget or DOM tree."""
    def __init__(self):
        super().__init__();self.frame=None;self.status={};self.faces=[];self.columns=1
        self.expression=False;self.motion_max=20
        self.setMinimumHeight(74)
    def resizeEvent(self,e):
        super().resizeEvent(e);self.reflow()
    def reflow(self):
        cols=max(1,(self.width()+8)//340)
        h=74 if not self.faces else math.ceil(len(self.faces)/cols)*(self.card_height()+8)-8
        self.columns=cols
        if self.minimumHeight()!=h:self.setFixedHeight(h)
    def card_height(self):return 258 if self.expression else 136
    def update_data(self,frame,status):
        self.frame=frame;self.status=status
        a=frame.decoded.packet.analysis if frame else None
        self.faces=sorted((f for f in ((a or {}).get("faces") or []) if isinstance(f,dict) and integer(f.get("track_id"))),key=lambda f:f["track_id"])
        self.expression=bool(status.get("expression_enabled"))
        self.motion_max=20
        for f in self.faces:
            for item in (f.get("activity") or {}).get("history",[]):
                if isinstance(item,list) and len(item)>=2 and number(item[1]):self.motion_max=max(self.motion_max,item[1])
        self.motion_max=math.ceil(self.motion_max/20)*20
        self.reflow();self.update()
    def crop(self,p,rect,b):
        if not self.frame or not box(b):return
        im=self.frame.decoded.image;w=im.width();h=im.height()
        a,y,c,d=b
        cx=(a+c)*w/2;cy=(y+d)*h/2;side=max((c-a)*w,(d-y)*h)*1.15
        src=C.QRectF(max(0,cx-side/2),max(0,cy-side/2),min(w,cx+side/2)-max(0,cx-side/2),min(h,cy+side/2)-max(0,cy-side/2))
        if src.width()<=0 or src.height()<=0:return
        scale=min(rect.width()/src.width(),rect.height()/src.height())
        dw,dh=src.width()*scale,src.height()*scale
        p.drawImage(C.QRectF(rect.x()+(rect.width()-dw)/2,rect.y()+(rect.height()-dh)/2,dw,dh),im,src)
    def chart(self,p,rect,history):
        p.setPen(pen(LINE,1))
        for v in (.5,1.):p.drawLine(C.QPointF(rect.left(),rect.top()+v*rect.height()),C.QPointF(rect.right(),rect.top()+v*rect.height()))
        path=G.QPainterPath();prev=None
        for row in history:
            if not isinstance(row,list) or len(row)<2:prev=None;continue
            age,value=row[:2]
            if not number(age) or not number(value) or not 0<=age<=10000 or value<0:prev=None;continue
            x=rect.left()+rect.width()*(1-age/10000)
            y=rect.bottom()-rect.height()*min(1,value/self.motion_max)
            if prev is not None and 0<=prev-age<=450:path.lineTo(x,y)
            else:path.moveTo(x,y)
            prev=age
        p.setPen(pen(ACCENT,1.8));p.drawPath(path)
    def card(self,p,r,f):
        x,y,w,h=r.x(),r.y(),r.width(),r.height()
        p.setBrush(G.QColor("#ffffff"));p.setPen(pen(LINE,1));p.drawRoundedRect(r,10,10)
        # Wide card: larger thumbnail, chart beside it, not an empty row beneath.
        thumb=116 if w>=360 else 94
        crop=C.QRectF(x+10,y+10,thumb,thumb)
        p.fillRect(crop,G.QColor("#e7eeed"));self.crop(p,crop,f.get("box"))
        a=f.get("activity") or {};tx=x+thumb+21;tw=w-thumb-31
        text(p,C.QRectF(tx,y+8,tw,22),f"F{f['track_id']:02d}",18,INK,True)
        quality={"ok":"Mesh available","small":"Face too small","budget":"Mesh budget"}.get(f.get("mesh_status"),"Mesh unavailable")
        packet=self.frame.decoded.packet if self.frame else None
        hp=head_record(f,packet.frame_id,packet.sensor_ns) if packet else None
        oriented=head_angles(hp)
        if oriented is not None:
            approx="≈ " if hp["mode"]=="approximate" else ""
            quality=approx+"  ".join(f"{k} {v:+.0f}°" for k,v in zip(("P","Y","R"),oriented))
        text(p,C.QRectF(tx,y+31,tw,15),quality,10,MUTED)
        text(p,C.QRectF(tx,y+47,tw,16),"Motion "+fmt(a.get("motion_pct_eye_distance_s"),"%/s"),12,ACCENT,True)
        text(p,C.QRectF(tx,y+65,tw,15),"Eye "+fmt(a.get("eye_opening_pct"),"%")+"  ·  Mouth "+fmt(a.get("mouth_opening_pct"),"%"),10,MUTED)
        text(p,C.QRectF(tx,y+81,tw,14),"Motion · last 10 s",10,MUTED)
        self.chart(p,C.QRectF(tx,y+96,tw,23),a.get("history") or [])
        text(p,C.QRectF(tx,y+119,tw,11),f"0–{self.motion_max}%/s",9,MUTED,False,Qt.AlignRight|Qt.AlignVCenter)
        if self.expression:
            text(p,C.QRectF(x+10,y+137,w-20,16),"Expression model · experimental",11,MUTED,True)
            entry=expression_for(f,self.frame.decoded.packet,self.status)
            if entry is None:
                text(p,C.QRectF(x+10,y+154,w-20,26),"Waiting for recent model sample",11,MUTED);return
            values,age=entry
            for i,(label,value) in enumerate(zip(EXPRESSION_LABELS,values)):
                yy=y+156+i*13
                text(p,C.QRectF(x+10,yy,60,13),label,10,MUTED)
                left=x+74;bw=max(5,w-113)
                p.fillRect(C.QRectF(left,yy+3,bw,7),G.QColor("#eaf0ef"))
                p.fillRect(C.QRectF(left,yy+3,bw*value,7),G.QColor(BAR_COLORS[i]))
                text(p,C.QRectF(x+w-37,yy,27,13),f"{value:.0%}",10,INK,False,Qt.AlignRight|Qt.AlignVCenter)
    def paintEvent(self,event):
        p=G.QPainter(self);p.setRenderHint(G.QPainter.Antialiasing,True)
        p.setRenderHint(G.QPainter.SmoothPixmapTransform,True)
        if not self.faces:
            text(p,C.QRectF(self.rect()),"No matched face observations",13,MUTED,False,Qt.AlignCenter);p.end();return
        w=(self.width()-(self.columns-1)*8)/self.columns;h=self.card_height()
        visible=event.rect()
        for i,f in enumerate(self.faces):
            r=C.QRectF((i%self.columns)*(w+8)+.5,(i//self.columns)*(h+8)+.5,w-1,h-1)
            if r.intersects(C.QRectF(visible)):self.card(p,r,f)
        p.end()
