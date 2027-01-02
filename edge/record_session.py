"""Laptop-side bounded recording. Standard library only during acquisition."""
import csv
import http.client
import io
import json
import os
import shutil
import struct
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from record_protocol import MAX_PACKET, read_packet

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

def atomic_json(path, obj):
    tmp=path.with_suffix(path.suffix+".tmp")
    with tmp.open("w",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def sync_close(f):
    try:
        f.flush();os.fsync(f.fileno())
    finally: f.close()

def ebml_size(n):
    for size in range(1,9):
        if 0<=n<(1<<(7*size))-1:
            return ((1<<(7*size))|n).to_bytes(size,"big")
    raise ValueError("EBML size out of range")

def element(id_,payload):
    return id_.to_bytes((id_.bit_length()+7)//8,"big")+ebml_size(len(payload))+payload

def uint(id_,n):
    return element(id_,n.to_bytes(max(1,(n.bit_length()+7)//8),"big"))

def string(id_,s):
    return element(id_,s.encode("ascii"))

class MJPEGMatroska:
    """Streaming Matroska with original JPEG blocks and ms PTS. No re-encoding.

    One keyframe cluster per JPEG. No cue index; exact sensor_ns and byte
    offsets are retained in frames.csv. Unknown segment size keeps completed
    clusters readable even if the process is interrupted. Duration patched
    on clean close. A conventional indexed MKV can be remuxed later.
    """
    def __init__(self,path,width,height,fps):
        self.f=path.open("xb")
        self.fps=fps;self.first=None;self.last=None;self.count=0
        self.last_ms=0
        header=b"".join([uint(0x4286,1),uint(0x42f7,1),uint(0x42f2,4),uint(0x42f3,8),
            string(0x4282,"matroska"),uint(0x4287,4),uint(0x4285,2)])
        self.f.write(element(0x1a45dfa3,header))
        self.f.write(bytes.fromhex("1853806701ffffffffffffff"))
        # The duration payload is the last 8 bytes of Info.
        info=b"".join([uint(0x2ad7b1,1_000_000),string(0x4d80,"MicroVision"),
                       string(0x5741,"MicroVision"),element(0x4489,struct.pack(">d",0.0))])
        self.f.write(element(0x1549a966,info));self.duration_at=self.f.tell()-8
        track=b"".join([uint(0xd7,1),uint(0x73c5,1),uint(0x83,1),uint(0x9c,0),
                        string(0x86,"V_MJPEG"),uint(0x23e383,round(1e9/fps)),
                        element(0xe0,uint(0xb0,width)+uint(0xba,height))])
        self.f.write(element(0x1654ae6b,element(0xae,track)))

    def write(self,jpeg,sensor_ns):
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):
            raise ValueError("invalid JPEG markers")
        if self.last is not None and sensor_ns<=self.last:
            raise ValueError("video sensor timestamp did not increase")
        if self.first is None:self.first=sensor_ns
        ms=(sensor_ns-self.first+500_000)//1_000_000
        if self.count and ms<=self.last_ms: raise ValueError("non-increasing video PTS")
        tc=uint(0xe7,ms)
        block=b"\xa3"+ebml_size(4+len(jpeg))+b"\x81\x00\x00\x80"
        prefix=b"\x1f\x43\xb6\x75"+ebml_size(len(tc)+len(block)+len(jpeg))+tc+block
        self.f.write(prefix);offset=self.f.tell()
        self.f.write(jpeg)
        self.last=sensor_ns;self.last_ms=ms;self.count+=1
        return offset,ms

    def close(self):
        if self.f.closed:return
        try:
            self.f.seek(self.duration_at)
            self.f.write(struct.pack(">d",self.last_ms+1000/self.fps if self.count else 0))
            self.f.seek(0,os.SEEK_END)
        finally:sync_close(self.f)

FRAME_FIELDS=["event_id","frame_id","sensor_ns","pts_ms","jpeg_offset","jpeg_bytes","source_id_gap","received_utc"]

class Segment:
    def __init__(self,root,number,info):
        self.name=f"part_{number:04d}"
        self.folder=root/(self.name+".partial")
        self.folder.mkdir()
        self.info=info
        self.events=(self.folder/"events.jsonl").open("x",encoding="utf-8",buffering=1)
        self.framefile=(self.folder/"frames.csv").open("x",newline="",encoding="utf-8",buffering=1)
        self.frames=csv.writer(self.framefile)
        self.frames.writerow(FRAME_FIELDS)
        self.video=None;self.video_bytes=0;self.preview=None;self.preview_bytes=0
        self.preview_file=None;self.preview_frames=None
        self.counts={};self.first=None;self.last=None

    def event(self,hdr,payload,gap,frame_floor=0):
        kind=hdr["kind"];received=utc()
        if self.first is None:self.first=hdr["event_id"]
        self.last=hdr["event_id"]
        if kind=="video":
            if self.video is None:
                self.video=MJPEGMatroska(self.folder/"clean_4k.mkv",*self.info["resolution"],self.info.get("archive_fps",self.info["fps"]))
            offset,ms=self.video.write(payload,hdr["sensor_ns"])
            self.frames.writerow([hdr["event_id"],hdr["source_seq"],hdr["sensor_ns"],ms,offset,len(payload),gap,received])
            self.video_bytes+=len(payload)
        elif kind=="preview":
            if self.preview is None:
                geometry=self.info.get("preview_resolution")
                if not geometry:raise ValueError("Preview archive geometry missing; update both devices")
                self.preview=MJPEGMatroska(self.folder/"preview_720p.mkv",*geometry,self.info["fps"])
                self.preview_file=(self.folder/"preview_frames.csv").open("x",newline="",encoding="utf-8",buffering=1)
                self.preview_frames=csv.writer(self.preview_file);self.preview_frames.writerow(FRAME_FIELDS)
            offset,ms=self.preview.write(payload,hdr["sensor_ns"])
            self.preview_frames.writerow([hdr["event_id"],hdr["source_seq"],hdr["sensor_ns"],ms,offset,len(payload),gap,received])
            self.preview_bytes+=len(payload)
        else:
            data=json.loads(payload)
            if kind=="analysis" and (data["frame_id"],data["sensor_ns"])!=(hdr["source_seq"],hdr["sensor_ns"]):
                raise ValueError("analysis identity mismatch")
            if kind=="motion" and data["frame_id"]!=hdr["source_seq"]:
                raise ValueError("motion identity mismatch")
            if kind=="expression":
                data["results"]={k:v for k,v in data.get("results",{}).items() if v["frame_id"]>frame_floor}
            if kind=="analysis":
                # Do not store the rolling pre-Start history or duplicate samples.
                for face in data.get("faces",[]):
                    if face.get("activity"):face["activity"].pop("history",None)
            self.events.write(json.dumps(dict(**hdr,received_utc=received,source_id_gap=gap,data=data),
                                         separators=(",",":"),allow_nan=False)+"\n")
        self.counts[kind]=self.counts.get(kind,0)+1

    def gap(self,first,last):
        self.events.write(json.dumps(dict(kind="history_gap",first_missing=first,last_missing=last,
                                          received_utc=utc()))+"\n")

    def close(self,commit=True):
        errors=[]
        closers=[v.close for v in (self.video,self.preview) if v is not None]
        for close in closers:
            try:close()
            except Exception as exc:errors.append(exc)
        for f in (self.framefile,self.preview_file,self.events):
            if f is not None and not f.closed:
                try:sync_close(f)
                except Exception as exc:errors.append(exc)
        if errors:raise errors[0]
        if not commit:return None
        self.folder.rename(self.folder.with_name(self.name))
        return dict(name=self.name,first_event=self.first,last_event=self.last,counts=self.counts,
                    video_payload_bytes=self.video_bytes,preview_payload_bytes=self.preview_bytes)

class EdgeClient:
    def __init__(self,url,token,activity=None):
        self.url=url.rstrip("/");self.token=token;self.lease=None;self.conn=None;self.activity=activity
        self.uri=urlsplit(self.url)
        if self.uri.scheme!="http" or not self.uri.hostname or self.uri.path or self.uri.username:
            raise ValueError("Expected private LAN HTTP URL")

    def exchange(self,conn,method,path,limit,body=None):
        headers={"Authorization":"Bearer "+self.token}
        if body is not None:headers["Content-Type"]="application/json"
        conn.request(method,path,body=body,headers=headers)
        if self.activity:self.activity("tx")
        with conn.getresponse() as r:
            if self.activity:self.activity("rx")
            data=r.read(limit+1)
            if len(data)>limit:raise ValueError("oversized recorder response")
            if r.status==204:return None
            if r.status!=200:raise HTTPError(self.url,r.status,r.reason,r.headers,io.BytesIO(data))
            return data

    def post(self,path,obj):
        conn=http.client.HTTPConnection(self.uri.hostname,self.uri.port,timeout=4)
        try:return json.loads(self.exchange(conn,"POST",path,65536,json.dumps(obj).encode()))
        finally:conn.close()

    def pair(self,pin):
        self.token=self.post("/pair",{"pin":pin})["token"]

    def begin(self,archive_preview=True):
        info=self.post("/record/start",{"archive_preview":archive_preview})
        self.lease=info.pop("lease")
        return info

    def finish(self):
        if self.conn:self.conn.close();self.conn=None
        if self.lease:
            try:self.post("/record/stop",{"lease":self.lease})
            except (OSError,http.client.HTTPException,ValueError):pass
            finally:self.lease=None

    def get(self,path,limit=MAX_PACKET):
        conn=http.client.HTTPConnection(self.uri.hostname,self.uri.port,timeout=4)
        try:return self.exchange(conn,"GET",path,limit)
        finally:conn.close()

    def info(self):
        return json.loads(self.get("/record/info",64*1024))

    def next(self,cursor,run_id):
        if self.conn is None:self.conn=http.client.HTTPConnection(self.uri.hostname,self.uri.port,timeout=4)
        try:
            data=self.exchange(self.conn,"GET","/record/next?"+urlencode(dict(after=cursor,run=run_id,lease=self.lease)),MAX_PACKET)
            return read_packet(data) if data is not None else None
        except Exception:
            self.conn.close();self.conn=None;raise

def record(client,root,segment_seconds,stop,progress,min_free_bytes=2*1024**3,outputs=None,on_commit=None):
    """Start at a fresh cursor; never write pre-start buffered events.
    Single disk writer, no accumulating laptop queue. Fail on source restart.
    """
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(root).free<min_free_bytes:
        raise OSError("Insufficient free disk space")
    try:
        info=(client.begin(archive_preview=(outputs or {}).get("archive_preview",True)) if isinstance(client,EdgeClient) else client.begin() if hasattr(client,"begin") else client.info())
        return _record(client,root,segment_seconds,stop,progress,min_free_bytes,outputs,info,on_commit)
    finally:
        if hasattr(client,"finish"):client.finish()

def _record(client,root,segment_seconds,stop,progress,min_free_bytes,outputs,info,on_commit=None):
    outputs=dict(outputs or {})
    if outputs.get("require_preview") and not info.get("preview_resolution"):
        raise ValueError("Update jrcore-edgeAI to v0.5.1 or later for the preview archive")
    session_id=datetime.now().strftime("%Y%m%d_%H%M%S")+"_"+uuid.uuid4().hex[:8]
    folder=root/session_id;folder.mkdir()
    manifest=dict(schema=2,session_id=session_id,state="recording",started_utc=utc(),
                  segment_seconds=segment_seconds,source=info,parts=[],history_missing=0,
                  source_id_gaps={},counts={},video_payload_bytes=0,preview_payload_bytes=0,
                  prestart_discarded=0,preview_discarded=0,outputs=outputs)
    cursor=info["latest"];last_source=dict(info["sources"])
    frame_floor=max(info.get("preview_frame",0),*(info["sources"].get(k,0) for k in ("video","preview","analysis","motion")))
    manifest["start_frame_floor"]=frame_floor
    mp=folder/"session.json";atomic_json(mp,manifest)
    if on_commit:on_commit(folder,manifest)
    first_clock=None;bucket=None;seg=None;last_clock=None;last_check=0
    failed_at=None;last_receive=time.monotonic()
    progress(dict(state="recording",session_id=session_id,folder=str(folder),frames=0,parts=0,bytes=0,history_missing=0,start_frame_floor=frame_floor))
    drain=bool(outputs.get("drain_on_stop",False));cutoff=None;drain_deadline=None
    try:
        while True:
            now=time.monotonic()
            if stop.is_set():
                if not drain:break
                if cutoff is None:
                    # Freeze the event cursor at Stop; writer catches up, not an
                    # endlessly growing stream. Nothing waits in the UI thread.
                    try:
                        tail=client.info()
                        if tail["run_id"]!=info["run_id"]:raise ValueError("Source restarted before stop")
                        cutoff=max(cursor,int(tail["latest"]))
                        manifest["stop_event_cutoff"]=cutoff
                        drain_deadline=time.monotonic()+15
                        progress(dict(state="stopping",remaining_events=max(0,cutoff-cursor)))
                    except (OSError,ValueError,KeyError,TypeError):
                        manifest["stop_tail"]="cutoff_unavailable";break
                if cursor>=cutoff:
                    manifest["stop_tail"]="drained";break
                if now>=drain_deadline:
                    manifest["stop_tail"]="deadline";break
            if now-last_check>=1:
                if shutil.disk_usage(folder).free<min_free_bytes:
                    manifest["stop_reason"]="disk_reserve";break
                last_check=now
            try:
                item=client.next(cursor,info["run_id"])
                failed_at=None
            except (OSError,URLError,http.client.HTTPException) as exc:
                if isinstance(exc,HTTPError) and 400<=exc.code<500 and exc.code not in (408,429):raise
                failed_at=failed_at or time.monotonic()
                if time.monotonic()-failed_at>15:raise
                progress(dict(state="reconnecting",message="Retrying from last saved event"))
                (time.sleep(.25) if stop.is_set() else stop.wait(.25));continue
            if stop.is_set() and not drain:break
            if item is None:
                if time.monotonic()-last_receive>15:raise TimeoutError("No recording events for 15 seconds")
                continue
            last_receive=time.monotonic();hdr,payload=item
            if hdr["run_id"]!=info["run_id"] or hdr["event_id"]<=cursor:raise ValueError("run/event ID mismatch")
            if cutoff is not None and hdr["event_id"]>cutoff:
                # Retained suffix begins after cutoff; all missing tail events
                # are accounted for without copying events from after Stop.
                manifest["history_missing"]+=max(0,cutoff-cursor)
                if seg is not None and cutoff>cursor:seg.gap(cursor+1,cutoff)
                manifest["stop_tail"]="evicted";cursor=cutoff;break
            clock=hdr["published_monotonic_ns"]
            if last_clock is not None and clock<last_clock:raise ValueError("publication clock reset")
            last_clock=clock
            if first_clock is None:first_clock=clock
            current=(clock-first_clock)//(segment_seconds*1_000_000_000)
            if seg is None or current!=bucket:
                if seg is not None:
                    manifest["parts"].append(seg.close());seg=None;atomic_json(mp,manifest)
                    if on_commit:on_commit(folder,manifest)
                bucket=current;seg=Segment(folder,len(manifest["parts"])+1,info)
            if hdr["event_id"]>cursor+1:
                seg.gap(cursor+1,hdr["event_id"]-1)
                manifest["history_missing"]+=hdr["event_id"]-cursor-1
            kind=hdr["kind"];seq=hdr["source_seq"];before=last_source.get(kind)
            if before is not None and seq<=before:raise ValueError("source sequence reset: "+kind)
            gap=max(0,seq-before-1) if before is not None else 0
            last_source[kind]=seq;cursor=hdr["event_id"]
            if kind in ("video","preview","analysis","motion") and seq<=frame_floor:
                manifest["prestart_discarded"]+=1
                continue
            if kind=="preview" and outputs.get("archive_preview") is False:
                # Compatibility with older engines: consume the cursor without writing JPEGs.
                manifest["preview_discarded"]+=1
                continue
            seg.event(hdr,payload,gap,frame_floor)
            manifest["source_id_gaps"][kind]=manifest["source_id_gaps"].get(kind,0)+gap
            manifest["counts"][kind]=manifest["counts"].get(kind,0)+1
            if kind=="video":manifest["video_payload_bytes"]+=len(payload)
            if kind=="preview":manifest["preview_payload_bytes"]+=len(payload)
            progress(dict(state="stopping" if stop.is_set() else "recording",
                          remaining_events=max(0,cutoff-cursor) if cutoff is not None else None,
                          frames=manifest["counts"].get("video",0),parts=len(manifest["parts"])+1,
                          bytes=manifest["video_payload_bytes"]+manifest["preview_payload_bytes"],
                          preview_frames=manifest["counts"].get("preview",0),
                          preview_id_gaps=manifest["source_id_gaps"].get("preview",0),elapsed_s=(clock-first_clock)/1e9,
                          history_missing=manifest["history_missing"],video_id_gaps=manifest["source_id_gaps"].get("video",0),
                          free_bytes=shutil.disk_usage(folder).free if kind=="telemetry" else None))
        if drain:progress(dict(state="saving"))
        if seg is not None:
            manifest["parts"].append(seg.close());seg=None
        manifest["state"]="complete"
        manifest["last_event_cursor"]=cursor
        manifest.setdefault("stop_reason","requested")
    except Exception as exc:
        if seg is not None:
            try:seg.close(commit=False)
            except Exception:pass
        manifest["state"]="incomplete";manifest["error"]=str(exc)[:400]
        raise
    finally:
        manifest["ended_utc"]=utc()
        atomic_json(mp,manifest)
        if on_commit and manifest["state"]=="complete":on_commit(folder,manifest)
    return folder
