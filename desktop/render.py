"""CPU QPainter composition. All geometry uses the exact decoded frame."""
from dataclasses import dataclass
import threading
import time
from qt_compat import QtCore as C, QtGui as G, Qt
from protocol import Latest, point, box, number, integer, motion_valid
from head_pose_format import record as head_record, axes as head_axes, AXIS_COLORS

POSE_EDGES=((0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))
CONTOURS=((33,160,158,133,153,144,33),(263,385,387,362,380,373,263),(61,40,37,0,267,270,291,321,314,17,84,91,61))
POSE="#70e6cf";FACE="#f0cb87";MESH="#d1fff7"

@dataclass(frozen=True)
class Layers:
    pose: bool=True
    face: bool=True
    mesh: bool=True
    heat: bool=False
    head: bool=True

@dataclass(frozen=True)
class Rendered:
    decoded: object
    image: object
    layers: Layers
    heat_applied: bool
    render_ms: float

def pts(value):
    return value if isinstance(value,list) else []
def confident(value):
    return point(value) and len(value)>=3 and number(value[2]) and value[2]>.4
def qp(p,w,h):return C.QPointF(p[0]*w,p[1]*h)
def pen(color,width):
    p=G.QPen(G.QColor(color));p.setWidthF(width);p.setCapStyle(Qt.RoundCap);p.setJoinStyle(Qt.RoundJoin)
    return p
def corners(path,b,w,h,limit,ratio):
    if not box(b):return
    x1,y1,x2,y2=b[0]*w,b[1]*h,b[2]*w,b[3]*h
    l=max(2,min(limit,(x2-x1)*ratio,(y2-y1)*ratio))
    for x,y,dx,dy in ((x1,y1,1,1),(x2,y1,-1,1),(x2,y2,-1,-1),(x1,y2,1,-1)):
        path.extend((C.QLineF(x+dx*l,y,x,y),C.QLineF(x,y,x,y+dy*l)))

def heat_image(grid):
    """32x18 (bounded) small lookup raster; smooth-scale in composition."""
    stops=((18,73,190),(20,216,220),(109,226,103),(255,205,82),(252,81,67))
    out=G.QImage(len(grid[0]),len(grid),G.QImage.Format_ARGB32)
    for y,row in enumerate(grid):
        for x,v in enumerate(row):
            n=min(1.,v/.4) if number(v) and v>.01 else 0.
            t=n*4;j=min(3,int(t));f=t-j
            rgb=[round(stops[j][i]*(1-f)+stops[j+1][i]*f) for i in range(3)]
            out.setPixelColor(x,y,G.QColor(*rgb,round(166*n**.67)))
    return out

class Composer:
    def __init__(self):
        self.heat_key=None;self.heat=None
    def compose(self,decoded,layers,motion=None,now=None):
        start=time.perf_counter()
        packet=decoded.packet
        img=decoded.image.convertToFormat(G.QImage.Format_RGB32).copy()
        w=img.width();h=img.height();s=max(.65,w/1280)
        p=G.QPainter(img);applied=False
        try:
            p.setRenderHint(G.QPainter.Antialiasing,True)
            if layers.heat and motion and motion_valid(packet,motion[0],motion[1],now):
                data,received=motion
                key=(data["frame_id"],received)
                if key!=self.heat_key:
                    self.heat=heat_image(data["grid"]);self.heat_key=key
                p.setRenderHint(G.QPainter.SmoothPixmapTransform,True)
                p.drawImage(C.QRectF(0,0,w,h),self.heat);applied=True
            a=packet.analysis
            if a:
                poses=[x for x in pts(a.get("poses")) if isinstance(x,dict)]
                faces=[x for x in pts(a.get("faces")) if isinstance(x,dict)]
                if layers.pose:
                    joints=G.QPolygonF();path=[];bounds=[]
                    for pose in poses:
                        b=pose.get("box");corners(bounds,b,w,h,24*s,.09)
                        points=pts(pose.get("points"))
                        for i,j in POSE_EDGES:
                            if max(i,j)<len(points) and confident(points[i]) and confident(points[j]):
                                path.append(C.QLineF(qp(points[i],w,h),qp(points[j],w,h)))
                        for q in points:
                            if confident(q):joints.append(qp(q,w,h))
                    p.setPen(pen(POSE,1.45*s));p.drawLines(path)
                    p.setPen(pen(POSE,3.6*s));p.drawPoints(joints)
                    p.setOpacity(.5);p.setPen(pen(POSE,s));p.drawLines(bounds);p.setOpacity(1.)
                if layers.face:
                    path=[];dots=G.QPolygonF()
                    for face in faces:
                        corners(path,face.get("box"),w,h,24*s,.19)
                        if not (layers.mesh and face.get("mesh_status")=="ok"):
                            for q in pts(face.get("points")):
                                if confident(q):dots.append(qp(q,w,h))
                    p.setPen(pen(FACE,1.6*s));p.drawLines(path)
                    p.setPen(pen(FACE,2.7*s));p.drawPoints(dots)
                    font=G.QFont("Segoe UI");font.setPixelSize(max(10,round(12*s)));p.setFont(font)
                    for face in faces:
                        b=face.get("box");fid=face.get("track_id")
                        if not box(b) or not integer(fid):continue
                        label=f"F{fid:02d}";tw=p.fontMetrics().horizontalAdvance(label)+10*s
                        x=max(0,min(w-tw,b[0]*w));y=max(0,b[1]*h-20*s)
                        p.fillRect(C.QRectF(x,y,tw,18*s),G.QColor("#d91a2329"))
                        p.setPen(G.QColor(FACE));p.drawText(C.QRectF(x,y,tw,18*s),Qt.AlignCenter,label)
                if layers.mesh:
                    dots=G.QPolygon();path=[]
                    for f in faces:
                        if f.get("mesh_status")!="ok":continue
                        points=pts(f.get("mesh"))
                        for q in points:
                            if point(q):dots.append(C.QPoint(round(q[0]*w),round(q[1]*h)))
                        b=f.get("box")
                        if box(b) and (b[2]-b[0])*w>=72*s:
                            for indices in CONTOURS:
                                previous=None
                                for i in indices:
                                    if i>=len(points) or not point(points[i]):previous=None;continue
                                    q=qp(points[i],w,h)
                                    if previous is not None:path.append(C.QLineF(previous,q))
                                    previous=q
                    p.setOpacity(1.);p.setRenderHint(G.QPainter.Antialiasing,False)
                    p.setPen(G.QPen(G.QColor(MESH),1));p.drawPoints(dots)
                    p.setRenderHint(G.QPainter.Antialiasing,True);p.setOpacity(.58)
                    p.setPen(pen(POSE,.9*s));p.drawLines(path);p.setOpacity(1.)
                if layers.head:
                    groups=[[],[],[]]
                    for face in faces:
                        a=head_axes(head_record(face,packet.frame_id,packet.sensor_ns))
                        if a:
                            for i,end in enumerate(a[1:]):groups[i].append(C.QLineF(qp(a[0],w,h),qp(end,w,h)))
                    p.setOpacity(.80)
                    for color,lines in zip(AXIS_COLORS,groups):
                        p.setPen(pen(color,1.25*s));p.drawLines(lines)
                    p.setOpacity(1.)
        finally:p.end()
        return Rendered(decoded,img,layers,applied,(time.perf_counter()-start)*1000)

class RenderWorker:
    def __init__(self,receiver,layers=Layers()):
        self.receiver=receiver;self.layers=Latest();self.layers.put(layers)
        self.output=Latest();self.health=Latest();self.stop=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True,name="native-compositor");self.thread.start()
    def configure(self,layers):
        self.layers.put(layers)
        if layers.heat:self.receiver.heat.set()
        else:self.receiver.heat.clear()
    def close(self):self.stop.set()
    def run(self):
        composer=Composer();last=None
        while not self.stop.is_set():
            seq,d=self.receiver.latest.get();ls,layers=self.layers.get()
            motion=self.receiver.motion.get()[1]
            key=(seq,ls)
            if d is None:
                if key!=last:self.output.clear();last=key
            elif key!=last:
                try:self.output.put(composer.compose(d,layers,motion));self.health.put(None)
                except Exception as exc:self.output.clear();self.health.put(str(exc)[:180])
                last=key
            self.stop.wait(.008)
