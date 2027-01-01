"""Synthetic rendering latency; NOT an accuracy, end-to-end, or hardware benchmark."""
import argparse,math,random,statistics,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"edge"))
from qt_compat import QtWidgets,QtGui,BINDING
from protocol import Packet
from network import Decoded
from render import Composer,Layers

def fixture(n):
    rng=random.Random(7)
    faces=[];poses=[]
    cols=math.ceil(math.sqrt(n*16/9));rows=math.ceil(n/cols)
    for i in range(n):
        col=i%cols;row=i//cols;cx=(col+.5)/cols;cy=(row+.5)/rows
        w=.65/cols;h=.60/rows
        b=[cx-w/2,cy-h/2,cx+w/2,cy+h/2]
        faces.append(dict(track_id=i+1,box=b,mesh_status="ok",mesh=[[cx+rng.uniform(-w/2,w/2),cy+rng.uniform(-h/2,h/2)] for _ in range(468)]))
        poses.append(dict(box=b,points=[[cx+rng.uniform(-w/2,w/2),cy+rng.uniform(-h/2,h/2),.9] for _ in range(17)]))
    return {"faces":faces,"poses":poses}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--iterations",type=int,default=60);args=p.parse_args()
    if args.iterations<5:p.error("At least 5 iterations")
    app=QtWidgets.QApplication([])
    im=QtGui.QImage(1280,720,QtGui.QImage.Format_RGB32);im.fill(QtGui.QColor("#303a40"))
    motion={"frame_id":1,"grid":[[.1]*32 for _ in range(18)]}
    print(BINDING,"| 1280x720 | synthetic poses + 468-point meshes + heatmap")
    print("faces   median ms   P95 ms   budget @15 FPS")
    for n in (1,8,30):
        d=Decoded(Packet(1,1,b"",fixture(n),time.monotonic()),im);c=Composer();times=[]
        for i in range(args.iterations+3):
            r=c.compose(d,Layers(heat=True),(motion,1),1.1)
            if i>=3:times.append(r.render_ms)
        p95=sorted(times)[math.ceil(len(times)*.95)-1]
        print(f"{n:5d} {statistics.median(times):11.2f} {p95:8.2f}   {'within' if p95<=66.67 else 'over'}")
if __name__=="__main__":main()
