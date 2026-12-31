#!/usr/bin/env python3
"""Laptop-side clean JPEG archive. Latest-only transport; gaps are explicit."""
import argparse
from pathlib import Path
import json
import struct
import time
import threading
from urllib.request import urlopen


def record_analysis(url,folder,stop,errors):
    last=0
    try:
        with (folder/"analysis.jsonl").open("x",encoding="utf-8") as log:
            while not stop.is_set():
                with urlopen(f"{url.rstrip('/')}/analysis?after={last}",timeout=5) as response:
                    if response.status==204: continue
                    obj=json.load(response)
                seq=int(obj["frame_id"])
                if seq<=last: raise ValueError("out-of-order metadata")
                obj["missing_before"]=max(0,seq-last-1) if last else 0
                log.write(json.dumps(obj)+"\n"); log.flush()
                last=seq
    except Exception as exc:
        errors.append(str(exc))
        stop.set()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://10.77.0.2:8000")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seconds",type=float,default=0)
    p.add_argument("--metadata",action="store_true",help="Also save latest AI metadata, independently of video")
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    last=0; first=None; dropped=0; count=0
    deadline=time.monotonic()+a.seconds if a.seconds>0 else float("inf")
    stop=threading.Event(); errors=[]; thread=None
    if a.metadata:
        thread=threading.Thread(target=record_analysis,args=(a.url,a.out,stop,errors),daemon=True)
        thread.start()
    with (a.out/"frames.jsonl").open("x",encoding="utf-8") as log:
        try:
            while time.monotonic()<deadline and not stop.is_set():
                with urlopen(f"{a.url.rstrip('/')}/archive?after={last}",timeout=5) as r:
                    if r.status==204: continue
                    payload=r.read(26*1024*1024)
                if len(payload)<4: raise ValueError("truncated archive packet")
                n=struct.unpack_from("<I",payload)[0]
                if n>2*1024*1024 or n>len(payload)-4: raise ValueError("invalid header size")
                meta=json.loads(payload[4:4+n])
                seq=int(meta["frame_id"]); jpeg=payload[4+n:]
                if seq<=last or not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
                    raise ValueError("invalid archive frame")
                gap=max(0,seq-last-1) if first is not None else 0
                if first is None: first=seq
                name=f"frame_{seq:09}.jpg"
                (a.out/name).write_bytes(jpeg)
                log.write(json.dumps(dict(frame_id=seq,sensor_ns=meta["sensor_ns"],file=name,missing_before=gap))+"\n")
                log.flush()
                dropped+=gap;count+=1;last=seq
        except KeyboardInterrupt: pass
        finally:
            stop.set()
            if thread: thread.join(6)
            print(f"Saved {count} JPEGs; missing frame IDs between first and last: {dropped}.")
    if errors: raise RuntimeError("Metadata receiver: "+errors[0])
if __name__=="__main__": main()
