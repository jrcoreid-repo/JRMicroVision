"""Small, bounded desktop protocol adapter for Edge v0.6.0."""
from dataclasses import dataclass
import json
import math
import struct
import threading
import time

MAX_PREVIEW = 8 * 1024 * 1024
MAX_HEADER = 2 * 1024 * 1024
EXPRESSION_LABELS = ("Angry","Disgust","Fearful","Happy","Neutral","Sad","Surprised")

@dataclass(frozen=True)
class Packet:
    frame_id: int
    sensor_ns: int
    jpeg: bytes
    analysis: dict | None
    received_at: float

def integer(value):
    return type(value) is int and value >= 0

def number(value):
    return type(value) in (int,float) and math.isfinite(value)

def point(value):
    return isinstance(value,(list,tuple)) and len(value)>=2 and type(value[0]) in (float,int) and type(value[1]) in (float,int) and 0<=value[0]<=1 and 0<=value[1]<=1

def box(value):
    return isinstance(value,(list,tuple)) and len(value)==4 and all(number(v) and 0<=v<=1 for v in value) and value[2]>value[0] and value[3]>value[1]

def parse_packet(data):
    if not isinstance(data,bytes) or not 5<len(data)<=MAX_PREVIEW:
        raise ValueError("Invalid preview packet length")
    size=struct.unpack_from("<I",data)[0]
    if not 2<=size<=MAX_HEADER or 4+size>=len(data):
        raise ValueError("Invalid preview header")
    header=json.loads(data[4:4+size])
    if not isinstance(header,dict):
        raise ValueError("Invalid preview metadata")
    fid,ns=header.get("frame_id"),header.get("sensor_ns")
    if not integer(fid) or fid==0 or not integer(ns) or ns==0:
        raise ValueError("Invalid frame identity")
    jpeg=data[4+size:]
    if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
        raise ValueError("Not a complete JPEG")
    a=header.get("analysis")
    if not isinstance(a,dict) or a.get("frame_id")!=fid or a.get("sensor_ns")!=ns:
        a=None
    return Packet(fid,ns,jpeg,a,time.monotonic())

class Latest:
    """One replaceable slot. Consumer never inherits a backlog."""
    def __init__(self):
        self.lock=threading.Lock()
        self.seq=0
        self.item=None
    def put(self,value):
        with self.lock:
            self.seq+=1
            self.item=value
            return self.seq
    def get(self):
        with self.lock:
            return self.seq,self.item
    def clear(self):
        return self.put(None)

def expression_for(face,packet,status):
    expr=status.get("expression")
    if face.get("mesh_status")!="ok" or not isinstance(expr,dict) or expr.get("state")!="running":
        return None
    if tuple(expr.get("labels") or ())!=EXPRESSION_LABELS:
        return None
    item=(expr.get("results") or {}).get(str(face.get("track_id")))
    if not isinstance(item,dict) or not integer(item.get("frame_id")) or item["frame_id"]>packet.frame_id or not integer(item.get("sensor_ns")):
        return None
    age=(packet.sensor_ns-item["sensor_ns"])/1e9
    scores=item.get("scores")
    if not 0<=age<=2.5 or not isinstance(scores,list) or len(scores)!=7 or not all(number(n) and 0<=n<=1 for n in scores) or abs(sum(scores)-1)>.01:
        return None
    return scores,age

def motion_valid(packet,motion,received_at,now=None):
    now=time.monotonic() if now is None else now
    if not isinstance(motion,dict) or not integer(motion.get("frame_id")) or not 0<=packet.frame_id-motion["frame_id"]<=12 or not 0<=now-received_at<1:
        return False
    grid=motion.get("grid")
    return isinstance(grid,list) and 0<len(grid)<=128 and isinstance(grid[0],list) and 0<len(grid[0])<=128 and all(isinstance(r,list) and len(r)==len(grid[0]) for r in grid)
