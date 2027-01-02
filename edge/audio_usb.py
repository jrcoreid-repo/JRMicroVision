"""USB audio preview only: native 48 kHz mono PCM -> bounded level/wave envelope.
No stored audio, no claimed camera synchronization. Times are host receive times.
"""
import glob
import math
import os
from pathlib import Path
import re
import selectors
import subprocess
import time

import numpy as np
from shared import encode_json

VIDPID=("1b3f","2008")
RATE=48000
CHUNK=960
WINDOW=4800
BINS=80

def discover(sysroot=Path("/sys/class/sound"),procroot=Path("/proc/asound"),devroot=Path("/dev/snd")):
    matches=[]
    for entry in sysroot.glob("card*"):
        m=re.fullmatch(r"card(\d+)",entry.name)
        if not m:continue
        n=m[1]
        if not (devroot/f"pcmC{n}D0c").exists():continue
        try:
            device=(entry/"device").resolve(strict=True)
            found=False
            for parent in (device,*device.parents):
                if (parent/"idVendor").exists() and (parent/"idProduct").exists():
                    found=((parent/"idVendor").read_text().strip().lower(),(parent/"idProduct").read_text().strip().lower())==VIDPID
                    break
            ident=(procroot/entry.name/"id").read_text().strip()
            if found and re.fullmatch(r"[A-Za-z0-9_]+",ident):matches.append(f"hw:CARD={ident},DEV=0")
        except OSError:continue
    return matches[0] if len(matches)==1 else None

def envelope(raw):
    if len(raw)!=WINDOW*2:raise ValueError("wrong PCM block size")
    x=np.frombuffer(raw,dtype="<i2").astype(np.float32)/32768.
    segments=x.reshape(BINS,-1)
    rms=float(np.sqrt(np.mean(x*x,dtype=np.float64)))
    peak=float(np.max(np.abs(x)))
    db=lambda v:round(20*math.log10(v),2) if v>0 else None
    return dict(sample_rate=RATE,channels=1,bins=np.stack([segments.min(1),segments.max(1)],axis=1).round(5).tolist(),
        rms_dbfs=db(rms),peak_dbfs=db(peak))

def worker(cfg,stop,target,stats):
    seq=0;sample_count=0;generation=0
    def publish(state,**d):
        nonlocal seq
        seq+=1;now=time.monotonic_ns()
        target.put(seq,now,encode_json(dict(state=state,sequence=seq,receive_monotonic_ns=now,
                    sample_count=sample_count,generation=generation,**d)))
    while not stop.is_set():
        proc=None
        try:
            device=discover()
            if not device:
                publish("waiting");stats.touch();stop.wait(1);continue
            generation+=1;sample_count=0
            publish("connecting")
            proc=subprocess.Popen(["arecord","-q","--fatal-errors","-D",device,"-t","raw","-f","S16_LE","-r",str(RATE),"-c","1",
                 "--period-size",str(CHUNK),"--buffer-size",str(CHUNK*4)],
                 stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
            buf=bytearray();last=time.monotonic()
            with selectors.DefaultSelector() as sel:
                sel.register(proc.stdout,selectors.EVENT_READ)
                while not stop.is_set():
                    stats.touch()
                    if proc.poll() is not None or time.monotonic()-last>2:break
                    if not sel.select(.2):continue
                    raw=os.read(proc.stdout.fileno(),WINDOW*2)
                    if not raw:break
                    last=time.monotonic();buf.extend(raw)
                    while len(buf)>=WINDOW*2:
                        start=time.monotonic();block=bytes(buf[:WINDOW*2]);del buf[:WINDOW*2]
                        sample_count+=WINDOW
                        publish("live",**envelope(block))
                        stats.update(elapsed=time.monotonic()-start,size=len(block))
        except Exception as exc:
            print("Audio preview unavailable:",type(exc).__name__,flush=True)
            stats.touch()
        finally:
            if proc is not None:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=1)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                proc.stdout.close()
        if not stop.is_set():
            try:publish("disconnected")
            except Exception:pass
            stats.touch();stop.wait(1)
