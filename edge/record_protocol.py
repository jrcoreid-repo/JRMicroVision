"""Bounded, in-memory recorder history. Caller serializes access with Cache.cv."""
from collections import OrderedDict
import json
import struct
import time
import uuid

MAX_PACKET = 32 * 1024 * 1024
MAX_HEADER = 64 * 1024

class RecordHistory:
    def __init__(self, limit_bytes=128*1024*1024, limit_events=4096):
        self.limit_bytes = limit_bytes
        self.limit_events = limit_events
        self.run_id = uuid.uuid4().hex
        self.events = OrderedDict()
        self.latest = 0
        self.bytes = 0
        self.sources = {}
        self.evicted = 0

    def publish(self, kind, source_seq, sensor_ns, payload):
        """Store immutable payload references, never wait for clients or disk."""
        self.latest += 1
        self.sources[kind] = source_seq
        hdr = dict(run_id=self.run_id,event_id=self.latest,kind=kind,
                   source_seq=source_seq,sensor_ns=sensor_ns,
                   published_monotonic_ns=time.monotonic_ns())
        cost = len(payload)+512  # accounting includes bounded per-event overhead
        if cost > self.limit_bytes or len(payload)>MAX_PACKET-MAX_HEADER-4:
            # Drop whole prefix, preserving a contiguous retained suffix.
            self.evicted += len(self.events)+1
            self.events.clear()
            self.bytes=0
            return
        self.events[self.latest]=(hdr,payload,cost)
        self.bytes+=cost
        while self.bytes>self.limit_bytes or len(self.events)>self.limit_events:
            _,(_,_,n)=self.events.popitem(last=False)
            self.bytes-=n
            self.evicted+=1

    def snapshot(self):
        return dict(run_id=self.run_id,latest=self.latest,
                    oldest=next(iter(self.events),self.latest+1),
                    bytes=self.bytes,limit_bytes=self.limit_bytes,
                    evicted=self.evicted,sources=dict(self.sources))

    def after(self, cursor):
        if not self.events or cursor>=self.latest:
            return None
        first=next(iter(self.events))
        event=self.events.get(max(first,cursor+1))
        return event[:2] if event else None

def event_header(hdr):
    data=json.dumps(hdr,separators=(",",":"),allow_nan=False).encode()
    if len(data)>MAX_HEADER: raise ValueError("event header oversized")
    return struct.pack("<I",len(data))+data

def read_packet(payload):
    if len(payload)<5 or len(payload)>MAX_PACKET:
        raise ValueError("invalid recorder packet size")
    n=struct.unpack_from("<I",payload)[0]
    if not 2<=n<=MAX_HEADER or 4+n>=len(payload):
        raise ValueError("invalid recorder header")
    hdr=json.loads(payload[4:4+n])
    for k in ("event_id","source_seq","published_monotonic_ns"):
        if type(hdr[k]) is not int or hdr[k]<1: raise ValueError("invalid "+k)
    if hdr["kind"] not in ("video","preview","analysis","motion","expression","telemetry"):
        raise ValueError("unknown recording event")
    if hdr["kind"]!="telemetry" and (type(hdr["sensor_ns"]) is not int or hdr["sensor_ns"]<0):
        raise ValueError("invalid sensor timestamp")
    return hdr,payload[4+n:]
