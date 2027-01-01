"""Post-session CSV exports and optional aligned MP4 rendering on the laptop.

Acquisition does not require Pillow or FFmpeg. The renderer does, and is
started only after recording stops. Tracks and model labels are temporary
visual observations, not identity, internal emotion, or student evaluation.
"""
import argparse
import csv
import gzip
import io
import json
import math
import shutil
import subprocess
from contextlib import ExitStack
from pathlib import Path
from record_session import MJPEGMatroska

LABELS=("Angry","Disgust","Fearful","Happy","Neutral","Sad","Surprised")
COLORS=("#d94b54","#729447","#8b6bc4","#d5a128","#8995a4","#4388c9","#199b9b")
EDGES=((0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16))
ACTIVITY=("motion_pct_eye_distance_s","eye_opening_pct","mouth_opening_pct")
BASE=["part","event_id","frame_id","sensor_ns"]
BOX=["x1","y1","x2","y2"]

def read_manifest(session):
    with (session/"session.json").open(encoding="utf-8") as f:return json.load(f)

def parts(session,manifest):
    return [session/p["name"] for p in manifest["parts"]]

def events(part,kind=None):
    with (part/"events.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec=json.loads(line)
            if kind is None or rec["kind"]==kind:yield rec

def columns(n,z="confidence"):
    return [f"p{i:03}_{ax}" for i in range(n) for ax in ("x","y",z)]

def points(row,n):
    return [v for i in range(n) for v in (list(row[i])[:3] if i<len(row) and len(row[i])>=3 else [None]*3)]

def bbox(obj):
    return obj.get("box",[None]*4)

def expression_samples(rec,high):
    # One classified crop per source frame; snapshots may repeat earlier samples.
    fresh=[(int(track),v) for track,v in rec["data"].get("results",{}).items() if v["frame_id"]>high]
    return sorted(fresh,key=lambda x:x[1]["frame_id"])

def export_csv(session):
    session=Path(session);m=read_manifest(session)
    dest=session/"data";temp=session/"data.partial"
    if dest.exists():return dest
    temp.mkdir()  # leave partial on error, never overwrite
    with ExitStack() as stack:
        def writer(name,fields,gz=False):
            path=temp/name
            f=stack.enter_context(gzip.open(path,"xt",encoding="utf-8",newline="",compresslevel=3) if gz
                                  else path.open("x",encoding="utf-8",newline=""))
            w=csv.writer(f);w.writerow(fields);return w
        frames=writer("frames.csv",["part","event_id","frame_id","sensor_ns","pts_ms","jpeg_offset","jpeg_bytes","source_id_gap","received_utc"])
        pose=writer("poses.csv",BASE+["pose_index","score"]+BOX+columns(17))
        face=writer("faces.csv",BASE+["face_index","track_id","score","mesh_status","source_face_min_px"]+BOX+columns(5))
        mesh=writer("facial_landmarks.csv.gz",BASE+["face_index","track_id"]+columns(468,"z"),True)
        activity=writer("facial_motion.csv",BASE+["face_index","track_id"]+list(ACTIVITY))
        expr=writer("expression_scores.csv",BASE+["track_id","score_mode"]+list(LABELS))
        motion=writer("motion_heatmap.csv.gz",BASE+["changed_fraction","interval_ms"]+[f"cell_{y}_{x}" for y in range(18) for x in range(32)],True)
        telemetry=writer("telemetry.csv",["part","event_id","published_monotonic_ns","received_utc","cpu0","cpu1","cpu2","cpu3","cpu_avg_30_samples",
                                          "cpu_peak_30_samples","ram_used_mib","ram_total_mib","temperature_c","record_buffer_bytes","record_buffer_evicted"])
        stages=writer("stages.csv",["part","event_id","published_monotonic_ns","received_utc","stage","count","fps","fps_sustained","skipped","failures","last_ms","age_s","mbps","bytes"])
        latency=writer("pipeline_latency.csv",BASE+["stage","last_ms","mean_ms","p95_ms","samples"])
        gaps=writer("history_gaps.csv",["part","first_missing_event","last_missing_event","received_utc"])
        detections=writer("observations.csv",BASE+["pose_count","face_count","mesh_accepted","source_id_gap"])
        high=0
        for p in parts(session,m):
            with (p/"frames.csv").open(encoding="utf-8",newline="") as f:
                for r in csv.reader(f):
                    if r[0]!="event_id":frames.writerow([p.name]+r)
            for rec in events(p):
                if rec["kind"]=="history_gap":
                    gaps.writerow([p.name,rec["first_missing"],rec["last_missing"],rec["received_utc"]]);continue
                kind=rec["kind"];d=rec["data"]
                base=[p.name,rec["event_id"],rec["source_seq"],rec["sensor_ns"]]
                if kind=="analysis":
                    detections.writerow(base+[len(d.get("poses",[])),len(d.get("faces",[])),(d.get("mesh_counts") or {}).get("accepted"),rec["source_id_gap"]])
                    for i,obj in enumerate(d.get("poses",[])):
                        pose.writerow(base+[i,obj.get("score")]+bbox(obj)+points(obj.get("points",[]),17))
                    for i,obj in enumerate(d.get("faces",[])):
                        fid=obj.get("track_id")
                        face.writerow(base+[i,fid,obj.get("score"),obj.get("mesh_status"),obj.get("source_face_min_px")]+bbox(obj)+points(obj.get("points",[]),5))
                        if obj.get("mesh_status")=="ok" and len(obj.get("mesh",[]))==468:
                            mesh.writerow(base+[i,fid]+points(obj["mesh"],468))
                        a=obj.get("activity",{})
                        activity.writerow(base+[i,fid]+[a.get(k) for k in ACTIVITY])
                    for k,v in d.get("timings_ms",{}).items():
                        roll=d.get("rolling_ms",{}).get(k,{})
                        latency.writerow(base+[k,v,roll.get("mean"),roll.get("p95"),roll.get("samples")])
                elif kind=="expression":
                    for track,v in expression_samples(rec,high):
                        expr.writerow([p.name,rec["event_id"],v["frame_id"],v["sensor_ns"],track,v.get("score_mode")]+v["scores"])
                        high=max(high,v["frame_id"])
                elif kind=="motion":
                    grid=d.get("grid")
                    flat=[v for row in grid for v in row] if grid else [None]*576
                    motion.writerow(base+[d.get("changed_fraction"),d.get("interval_ms")]+flat)
                elif kind=="telemetry":
                    s=d.get("system",{});cpu=s.get("cpu_percent",{});b=d.get("record_buffer",{})
                    t=[p.name,rec["event_id"],rec["published_monotonic_ns"],rec["received_utc"]]
                    telemetry.writerow(t+[cpu.get(f"cpu{i}") for i in range(4)]+[s.get(k) for k in
                        ("cpu_avg_30_samples","cpu_peak_30_samples","ram_used_mib","ram_total_mib","temperature_c")]+[b.get("bytes"),b.get("evicted")])
                    for k,v in d.get("stages",{}).items():
                        stages.writerow(t+[k]+[v.get(field) for field in ("count","fps","fps_sustained","skipped","failures","last_ms","age_s","mbps","bytes")])
    temp.rename(dest)
    return dest

def all_events(session,m,kind):
    for p in parts(session,m):yield from events(p,kind)

class MatchStream:
    """Streaming join, at most one pending event. Never join mismatched timestamps."""
    def __init__(self,rows):
        self.rows=iter(rows);self.next=next(self.rows,None)
    def exact(self,seq,ts):
        while self.next is not None and self.next["source_seq"]<seq:self.next=next(self.rows,None)
        if self.next is not None and (self.next["source_seq"],self.next["sensor_ns"])==(seq,ts):
            return self.next["data"]
        return None

def draw_overlay(image,data):
    from PIL import ImageDraw
    draw=ImageDraw.Draw(image);w,h=image.size
    def valid(p,confidence=False):
        return len(p)>=3 and all(math.isfinite(x) for x in p[:3]) and 0<=p[0]<=1 and 0<=p[1]<=1 and (not confidence or p[2]>.4)
    def xy(p):return (round(p[0]*(w-1)),round(p[1]*(h-1)))
    teal="#64e0cf";amber="#ffce74"
    line=max(1,round(w/960))
    for p in data.get("poses",[]):
        pts=p.get("points",[])
        for i,j in EDGES:
            if max(i,j)<len(pts) and valid(pts[i],True) and valid(pts[j],True):draw.line([xy(pts[i]),xy(pts[j])],fill=teal,width=line)
        for pt in pts:
            if valid(pt,True):
                x,y=xy(pt);draw.ellipse((x-line,y-line,x+line,y+line),fill=teal)
    for f in data.get("faces",[]):
        box=f.get("box")
        if box and len(box)==4:
            x,y=xy(box[:2]);x2,y2=xy(box[2:])
            if x2>x and y2>y:
                l=min(22,max(2,min(x2-x,y2-y)//5))
                for a,b,dx,dy in ((x,y,1,1),(x2,y,-1,1),(x,y2,1,-1),(x2,y2,-1,-1)):
                    draw.line([(a+dx*l,b),(a,b),(a,b+dy*l)],fill=amber,width=line)
                if f.get("track_id") is not None:draw.text((x,max(0,y-13)),f"F{f['track_id']:02}",fill=amber,stroke_width=1,stroke_fill="#182026")
        dense=f.get("mesh_status")=="ok"
        for pt in f.get("mesh",[]) if dense else f.get("points",[]):
            if valid(pt,not dense):
                x,y=xy(pt);draw.point((x,y),fill="#d7f5ee" if dense else amber)

def render_session(session):
    # Keep original camera time as VFR PTS (ms) using local streaming MJPEG,
    # then transcode only the rendered video to H.264.
    from PIL import Image
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:raise RuntimeError("FFmpeg not found on PATH; install FFmpeg before MP4 render")
    session=Path(session);m=read_manifest(session);info=m["source"]
    w,h=info["resolution"];width=min(w,1920);height=max(2,round(h*width/w/2)*2)
    matcher=MatchStream(all_events(session,m,"analysis"))
    outputs=[]
    for part in parts(session,m):
        clean=part/"clean_4k.mkv"
        if not clean.exists():continue
        result=part/"rendered_1080p.mp4"
        scratch=part/"rendered_work.mkv";partial=part/"rendered_1080p.partial.mp4"
        # Advance the matcher even on skipped existing outputs.
        if result.exists():
            with (part/"frames.csv").open(encoding="utf-8",newline="") as f:
                for row in csv.DictReader(f):matcher.exact(int(row["frame_id"]),int(row["sensor_ns"]))
            outputs.append(str(result.relative_to(session)));continue
        if scratch.exists() or partial.exists():raise RuntimeError("Partial render exists; preserve or remove it before retry")
        v=MJPEGMatroska(scratch,width,height,info["fps"])
        try:
            with clean.open("rb") as src,(part/"frames.csv").open(encoding="utf-8",newline="") as frames:
                for row in csv.DictReader(frames):
                    if shutil.disk_usage(part).free<512*1024**2:raise OSError("Disk reserve reached during rendering")
                    seq,ts=int(row["frame_id"]),int(row["sensor_ns"])
                    src.seek(int(row["jpeg_offset"]));jpeg=src.read(int(row["jpeg_bytes"]))
                    with Image.open(io.BytesIO(jpeg)) as original:
                        image=original.convert("RGB")
                        if image.size!=(width,height):image=image.resize((width,height),Image.Resampling.BILINEAR)
                    data=matcher.exact(seq,ts)
                    if data is not None:draw_overlay(image,data)
                    out=io.BytesIO();image.save(out,"JPEG",quality=90);v.write(out.getvalue(),ts)
        finally:v.close()
        # ffmpeg may take time; never runs during the recording.
        subprocess.run([ffmpeg,"-nostdin","-v","error","-n","-i",str(scratch),"-c:v","libx264","-preset","fast",
                        "-crf","21","-pix_fmt","yuv420p","-fps_mode","passthrough","-movflags","+faststart",str(partial)],check=True)
        partial.rename(result);scratch.unlink();outputs.append(str(result.relative_to(session)))
    return outputs

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session",type=Path);ap.add_argument("--render",action="store_true")
    a=ap.parse_args()
    print("CSV:",export_csv(a.session))
    if a.render:print("Rendered:",render_session(a.session))
