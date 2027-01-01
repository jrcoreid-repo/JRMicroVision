"""Native live video widget and virtualized paint-only face cards."""
import math
from qt_compat import QtCore as C, QtGui as G, QtWidgets as W, Qt
from protocol import box, integer, number, expression_for, EXPRESSION_LABELS
from render import pen

ACCENT="#168675";INK="#182a30";MUTED="#65767c";LINE="#dbe3e2"
BAR_COLORS=("#d96f65","#92b086","#ad91c8","#e0af52","#8da4ad","#72a7d6","#e69c75")

def text(p,rect,string,size=13,color=INK,bold=False,flags=Qt.AlignLeft|Qt.AlignVCenter):
    f=G.QFont("Segoe UI");f.setPixelSize(size);f.setBold(bold)
    p.setFont(f);p.setPen(G.QColor(color));p.drawText(rect,flags,str(string))

def fmt(value,suffix="",digits=1):
    return f"{value:.{digits}f}{suffix}" if number(value) else "—"

class VideoWidget(W.QWidget):
    def __init__(self,on_paint):
        super().__init__();self.frame=None;self.on_paint=on_paint
        self.setMinimumHeight(240);self.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Fixed)
        self.setMaximumWidth(1200);self.setFixedHeight(430)
    def set_frame(self,frame):
        self.frame=frame;self.update()
    def paintEvent(self,event):
        p=G.QPainter(self);p.setRenderHint(G.QPainter.Antialiasing,True)
        p.fillRect(self.rect(),G.QColor("#101b20"))
        if self.frame:
            im=self.frame.image
            scale=min(self.width()/im.width(),self.height()/im.height())
            ww=im.width()*scale;hh=im.height()*scale
            p.setRenderHint(G.QPainter.SmoothPixmapTransform,True)
            p.drawImage(C.QRectF((self.width()-ww)/2,(self.height()-hh)/2,ww,hh),im)
        else:
            text(p,C.QRectF(self.rect()),"Waiting for camera",15,"#b6c5c9",False,Qt.AlignCenter)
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
        cols=max(1,(self.width()+12)//350)
        h=74 if not self.faces else math.ceil(len(self.faces)/cols)*(self.card_height()+12)-12
        self.columns=cols
        if self.minimumHeight()!=h:self.setFixedHeight(h)
    def card_height(self):return 324 if self.expression else 194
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
        crop=C.QRectF(x+12,y+12,106,106)
        p.fillRect(crop,G.QColor("#e7eeed"));self.crop(p,crop,f.get("box"))
        a=f.get("activity") or {};tx=x+130;tw=w-142
        text(p,C.QRectF(tx,y+10,tw,25),f"F{f['track_id']:02d}",20,INK,True)
        quality={"ok":"Mesh available","small":"Face too small","budget":"Mesh budget"}.get(f.get("mesh_status"),"Mesh unavailable")
        text(p,C.QRectF(tx,y+38,tw,18),quality,11,MUTED)
        text(p,C.QRectF(tx,y+60,tw,19),"Motion  "+fmt(a.get("motion_pct_eye_distance_s"),"%/s"),12,ACCENT,True)
        text(p,C.QRectF(tx,y+79,tw,19),"Eye "+fmt(a.get("eye_opening_pct"),"%")+"   Mouth "+fmt(a.get("mouth_opening_pct"),"%"),11,MUTED)
        text(p,C.QRectF(x+12,y+124,w-24,19),"Facial motion · last 10 s",11,MUTED)
        self.chart(p,C.QRectF(x+13,y+145,w-26,34),a.get("history") or [])
        text(p,C.QRectF(x+12,y+179,w-24,15),f"0–{self.motion_max}%/s",10,MUTED,False,Qt.AlignRight|Qt.AlignVCenter)
        if self.expression:
            text(p,C.QRectF(x+12,y+196,w-24,17),"Expression model · experimental",11,MUTED,True)
            entry=expression_for(f,self.frame.decoded.packet,self.status)
            if entry is None:
                text(p,C.QRectF(x+12,y+220,w-24,35),"Waiting for recent model sample",12,MUTED);return
            values,age=entry
            for i,(label,value) in enumerate(zip(EXPRESSION_LABELS,values)):
                yy=y+218+i*14
                text(p,C.QRectF(x+12,yy,61,14),label,10,MUTED)
                left=x+76;bw=max(5,w-125)
                p.fillRect(C.QRectF(left,yy+4,bw,7),G.QColor("#eaf0ef"))
                p.fillRect(C.QRectF(left,yy+4,bw*value,7),G.QColor(BAR_COLORS[i]))
                text(p,C.QRectF(x+w-43,yy,31,14),f"{value:.0%}",10,INK,False,Qt.AlignRight|Qt.AlignVCenter)
    def paintEvent(self,event):
        p=G.QPainter(self);p.setRenderHint(G.QPainter.Antialiasing,True)
        p.setRenderHint(G.QPainter.SmoothPixmapTransform,True)
        if not self.faces:
            text(p,C.QRectF(self.rect()),"No matched face observations",13,MUTED,False,Qt.AlignCenter);p.end();return
        w=(self.width()-(self.columns-1)*12)/self.columns;h=self.card_height()
        visible=event.rect()
        for i,f in enumerate(self.faces):
            r=C.QRectF((i%self.columns)*(w+12)+.5,(i//self.columns)*(h+12)+.5,w-1,h-1)
            if r.intersects(C.QRectF(visible)):self.card(p,r,f)
        p.end()
