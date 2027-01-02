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
import sys
from contextlib import ExitStack
from pathlib import Path
from record_session import MJPEGMatroska,FRAME_FIELDS
from head_pose_format import record as head_record, angles as head_angles, axes as head_axes, ANGLE_KEYS, AXIS_COLORS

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

def export_csv(session,progress=None,part_source=None,manifest=None):
    session=Path(session);m=manifest if manifest is not None else read_manifest(session)
    dest=session/"data";temp=session/"data.partial"
    if dest.exists():return dest
    temp.mkdir()  # leave partial on error, never overwrite
    with ExitStack() as stack:
        def writer(name,fields,gz=False):
            path=temp/name
            f=stack.enter_context(gzip.open(path,"xt",encoding="utf-8",newline="",compresslevel=3) if gz
                                  else path.open("x",encoding="utf-8",newline=""))
            w=csv.writer(f);w.writerow(fields);return w
        frames=writer("frames.csv",["part"]+FRAME_FIELDS)
        preview_frames=writer("preview_frames.csv",["part"]+FRAME_FIELDS) if m.get("outputs",{}).get("archive_preview") is not False else None
        pose=writer("poses.csv",BASE+["pose_index","score"]+BOX+columns(17))
        face=writer("faces.csv",BASE+["face_index","track_id","score","mesh_status","source_face_min_px"]+BOX+columns(5))
        mesh=writer("facial_landmarks.csv.gz",BASE+["face_index","track_id"]+columns(468,"z"),True)
        activity=writer("facial_motion.csv",BASE+["face_index","track_id"]+list(ACTIVITY))
        headpose=writer("head_pose.csv",BASE+["face_index","track_id","status","mode","hfov_deg","reprojection_px","relative_error"]+list(ANGLE_KEYS))
        expr=writer("expression_scores.csv",BASE+["track_id","score_mode"]+list(LABELS))
        motion=writer("motion_heatmap.csv.gz",BASE+["changed_fraction","interval_ms"]+[f"cell_{y}_{x}" for y in range(18) for x in range(32)],True)
        telemetry=writer("telemetry.csv",["part","event_id","published_monotonic_ns","received_utc","cpu0","cpu1","cpu2","cpu3","cpu_avg_30_samples",
                                          "cpu_peak_30_samples","ram_used_mib","ram_total_mib","temperature_c","record_buffer_bytes","record_buffer_evicted","ethernet_rx_bps","ethernet_tx_bps","ethernet_total_bps"])
        camera_keys=("auto_exposure","exposure_us","gain","ev","flicker_hz","auto_white_balance","red_gain","blue_gain","brightness","contrast","saturation","sharpness")
        camera_log=writer("camera_controls.csv",["part","event_id","published_monotonic_ns","received_utc","revision","observed_frame_id","observed_sensor_ns","actual_exposure_us","actual_gain","actual_digital_gain","actual_colour_temp_k","actual_red_gain","actual_blue_gain","actual_frame_duration_us"]+["requested_"+k for k in camera_keys])
        stages=writer("stages.csv",["part","event_id","published_monotonic_ns","received_utc","stage","count","fps","fps_sustained","skipped","failures","last_ms","age_s","mbps","bytes"])
        latency=writer("pipeline_latency.csv",BASE+["stage","last_ms","mean_ms","p95_ms","samples"])
        gaps=writer("history_gaps.csv",["part","first_missing_event","last_missing_event","received_utc"])
        detections=writer("observations.csv",BASE+["pose_count","face_count","mesh_accepted","source_id_gap"])
        high=0
        session_parts=part_source() if part_source else parts(session,m);read_count=0
        for part_index,p in enumerate(session_parts,1):
            if progress:progress(f"Segment {part_index} · reading metadata")
            for filename,output in (("frames.csv",frames),("preview_frames.csv",preview_frames)):
                if output is None or not (p/filename).exists():continue
                with (p/filename).open(encoding="utf-8",newline="") as f:
                    for r in csv.reader(f):
                        if r[0]!="event_id":output.writerow([p.name]+r)
            for rec in events(p):
                read_count+=1
                if read_count%256==0:
                    if part_source and shutil.disk_usage(session).free<2*1024**3:raise OSError("Disk reserve reached during CSV export")
                    if progress:progress(f"Segment {part_index} · {read_count:,} metadata events read")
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
                        hp=head_record(obj,rec["source_seq"],rec["sensor_ns"])
                        if hp:
                            headpose.writerow(base+[i,fid]+[hp.get(k) for k in ("status","mode","hfov_deg","reprojection_px","relative_error")]+list(head_angles(hp) or (None,None,None)))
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
                        ("cpu_avg_30_samples","cpu_peak_30_samples","ram_used_mib","ram_total_mib","temperature_c")]+[b.get("bytes"),b.get("evicted")]+[(s.get("ethernet") or {}).get(k) for k in ("rx_bps","tx_bps","total_bps")])
                    camera=d.get("camera")
                    if isinstance(camera,dict):
                        a=camera.get("actual") or {};requested=camera.get("settings") or {};gains=a.get("ColourGains") or [None,None]
                        camera_log.writerow(t+[camera.get("revision"),a.get("frame_id"),a.get("sensor_ns"),a.get("ExposureTime"),a.get("AnalogueGain"),a.get("DigitalGain"),a.get("ColourTemperature"),*gains[:2],a.get("FrameDuration")]+[requested.get(k) for k in camera_keys])
                    for k,v in d.get("stages",{}).items():
                        stages.writerow(t+[k]+[v.get(field) for field in ("count","fps","fps_sustained","skipped","failures","last_ms","age_s","mbps","bytes")])
    if progress:progress("Finalizing CSV files")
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
        a=head_axes(head_record(f,data.get("frame_id"),data.get("sensor_ns")))
        if a:
            for color,end in zip(AXIS_COLORS,a[1:]):draw.line([xy(a[0]),xy(end)],fill=color,width=line)

def find_ffmpeg():
    path=shutil.which("ffmpeg")
    if path:return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError,RuntimeError,OSError):return None

def run_ffmpeg_quiet(args):
    """Run a console encoder without creating a console in a Windows GUI app."""
    kwargs=dict(stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,check=True)
    if sys.platform=="win32":
        kwargs["creationflags"]=subprocess.CREATE_NO_WINDOW
    try:
        return subprocess.run(args,**kwargs)
    except subprocess.CalledProcessError as exc:
        # Surface encoder errors in the existing export dialog instead of a console.
        message=(exc.stderr or b"").decode("utf-8",errors="replace").strip()
        raise RuntimeError(f"FFmpeg failed (exit {exc.returncode}): {message[-220:] or 'no error output'}") from exc


def audio_info(part):
    """Optional PCM WAV + clock sidecar; never guess camera/audio alignment."""
    import wave
    wav=part/"audio.wav";sidecar=part/"audio.json"
    if not wav.exists() and not sidecar.exists():return None
    if not wav.is_file() or not sidecar.is_file():
        raise ValueError(f"{part.name}: audio.wav requires audio.json (and vice versa)")
    with sidecar.open(encoding="utf-8") as f:meta=json.load(f)
    start=meta.get("start_sensor_ns")
    if type(start) is not int or start<0 or meta.get("clock")!="camera_sensor_ns":
        raise ValueError(f"{part.name}: audio start_sensor_ns must use camera_sensor_ns clock")
    with wave.open(str(wav),"rb") as f:
        duration=f.getnframes()/f.getframerate()
        if duration<=0:raise ValueError(f"{part.name}: empty audio")
        return dict(start_sensor_ns=start,duration_s=duration,rate_hz=f.getframerate(),channels=f.getnchannels())


def render_audio_args(part,index_name,fps):
    audio=audio_info(part)
    if audio is None:return []
    first=last=None
    with (part/index_name).open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            ts=int(row["sensor_ns"])
            if first is None:first=ts
            last=ts
    if first is None:raise ValueError(f"{part.name}: audio cannot align without source frames")
    offset=(audio["start_sensor_ns"]-first)/1e9
    duration=(last-first)/1e9+1/fps
    if offset>=duration or offset+audio["duration_s"]<=0:
        raise ValueError(f"{part.name}: audio does not overlap source video")
    # Trim audio recorded before the first frame, or insert silence before
    # late audio. Pad the tail without shortening the video.
    filt=(f"atrim=start={-offset:.9f},asetpts=PTS-STARTPTS" if offset<0
          else f"adelay={round(offset*1000)}:all=1")
    filt+=f",apad,atrim=duration={duration:.9f}"
    return ["-i",str(part/"audio.wav"),"-map","0:v:0","-map","1:a:0","-af",filt,
            "-c:a","aac","-b:a","128k"]


def render_session(session,source="full",progress=None,output_dir=None,cancel=None):
    # Keep original camera time as VFR PTS (ms) using local streaming MJPEG,
    # then transcode only the rendered video to H.264.
    from PIL import Image
    ffmpeg=find_ffmpeg()
    if not ffmpeg:raise RuntimeError("FFmpeg not found on PATH; install FFmpeg before MP4 render")
    session=Path(session);m=read_manifest(session);info=m["source"]
    if source not in ("full","preview"):raise ValueError("Unknown render source")
    if source=="preview":
        if not info.get("preview_resolution"):raise ValueError("Session has no preview archive")
        w,h=info["preview_resolution"];width=min(w,1280)
        video_name="preview_720p.mkv";index_name="preview_frames.csv";suffix="720p"
    else:
        w,h=info["resolution"];width=min(w,1920)
        video_name="clean_4k.mkv";index_name="frames.csv";suffix="1080p"
    height=max(2,round(h*width/w/2)*2)
    matcher=MatchStream(all_events(session,m,"analysis"))
    outputs=[]
    session_parts=parts(session,m);drawn=0
    for part_index,part in enumerate(session_parts,1):
        if cancel and cancel():break
        if progress:progress(f"Segment {part_index}/{len(session_parts)} · drawing overlays")
        clean=part/video_name
        if not clean.exists():continue
        target=Path(output_dir)/part.name if output_dir is not None else part
        target.mkdir(parents=True,exist_ok=True)
        result=target/f"rendered_{suffix}.mp4"
        scratch=target/f"rendered_{suffix}_work.mkv";partial=target/f"rendered_{suffix}.partial.mp4"
        # Advance the matcher even on skipped existing outputs.
        if result.exists():
            with (part/index_name).open(encoding="utf-8",newline="") as f:
                for row in csv.DictReader(f):matcher.exact(int(row["frame_id"]),int(row["sensor_ns"]))
            outputs.append(str(result.relative_to(session)));continue
        if scratch.exists() or partial.exists() or (output_dir is None and source=="full" and (part/"rendered_work.mkv").exists()):raise RuntimeError("Partial render exists; preserve or remove it before retry")
        audio_args=render_audio_args(part,index_name,info.get("archive_fps",info["fps"])) if output_dir is not None and source=="full" else []
        v=MJPEGMatroska(scratch,width,height,info.get("archive_fps",info["fps"]) if source=="full" else info["fps"])
        try:
            with clean.open("rb") as src,(part/index_name).open(encoding="utf-8",newline="") as frames:
                for row in csv.DictReader(frames):
                    if shutil.disk_usage(target).free<512*1024**2:raise OSError("Disk reserve reached during rendering")
                    seq,ts=int(row["frame_id"]),int(row["sensor_ns"])
                    src.seek(int(row["jpeg_offset"]));jpeg=src.read(int(row["jpeg_bytes"]))
                    with Image.open(io.BytesIO(jpeg)) as original:
                        image=original.convert("RGB")
                        if image.size!=(width,height):image=image.resize((width,height),Image.Resampling.BILINEAR)
                    data=matcher.exact(seq,ts)
                    if data is not None:draw_overlay(image,data)
                    out=io.BytesIO();image.save(out,"JPEG",quality=90);v.write(out.getvalue(),ts)
                    drawn+=1
                    if progress and drawn%30==0:progress(f"Segment {part_index}/{len(session_parts)} · {drawn:,} frames drawn")
        finally:v.close()
        # ffmpeg may take time; never runs during the recording.
        if progress:progress(f"Segment {part_index}/{len(session_parts)} · encoding H.264 MP4")
        args=[ffmpeg,"-nostdin","-v","error","-n","-i",str(scratch)]
        # New offline projects may include a sidecar WAV in the exact camera clock.
        # Legacy exports and sessions without audio are unchanged.
        args+=audio_args
        args+=["-c:v","libx264","-preset","fast","-crf","21","-pix_fmt","yuv420p",
               "-fps_mode","passthrough","-movflags","+faststart",str(partial)]
        run_ffmpeg_quiet(args)
        partial.rename(result);scratch.unlink();outputs.append(str(result.relative_to(session)))
    return outputs

def crop_bounds(box,width,height,min_px=64):
    """Clipped face box in original image pixels, with no extrapolation."""
    if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box):
        return None
    x1=max(0,min(width,math.floor(box[0]*width)))
    y1=max(0,min(height,math.floor(box[1]*height)))
    x2=max(0,min(width,math.ceil(box[2]*width)))
    y2=max(0,min(height,math.ceil(box[3]*height)))
    return (x1,y1,x2,y2) if min(x2-x1,y2-y1)>=min_px else None

def export_face_samples(session,progress=None,part_source=None,manifest=None):
    """Opt-in photos from exact clean 4K frames, sampled globally in sensor time.

    No recognition, emotion labeling or cross-session matching. One interval
    tick samples all adequately sized detected boxes; no new image is written
    when no valid matched observation exists. No full-session image buffer.
    """
    from PIL import Image
    session=Path(session);m=manifest if manifest is not None else read_manifest(session)
    choices=m.get("outputs",{})
    interval=choices.get("face_sample_seconds",0)
    if choices.get("face_sample_consent") is not True or type(interval) is not int or not 5<=interval<=300:
        raise ValueError("Face photo export was not explicitly consented/enabled at Start")
    dest=session/"face_samples";temp=session/"face_samples.partial"
    if dest.exists():
        with (dest/"summary.json").open(encoding="utf-8") as f:return json.load(f)
    temp.mkdir()
    matcher=MatchStream((rec for p in part_source() for rec in events(p,"analysis")) if part_source else all_events(session,m,"analysis"))
    next_due=None;counts=dict(samples=0,ticks=0,eligible_video_frames=0,matched_frames=0,unmatched_frames=0,detected_boxes=0,small_or_invalid_boxes=0,interval_seconds=interval,min_source_px=64,max_saved_edge_px=512)
    with (temp/"index.csv").open("x",encoding="utf-8",newline="") as log:
        writer=csv.writer(log)
        writer.writerow(["part","frame_id","sensor_ns","face_index","track_id","detection_score","x1_px","y1_px","x2_px","y2_px",
                         "saved_width","saved_height","file"])
        session_parts=part_source() if part_source else parts(session,m);scanned=0
        for part_index,part in enumerate(session_parts,1):
            if progress:progress(f"Segment {part_index} · finding matched face crops")
            clean=part/"clean_4k.mkv"
            if not clean.exists():continue
            with clean.open("rb") as src,(part/"frames.csv").open(encoding="utf-8",newline="") as frames:
                for row in csv.DictReader(frames):
                    scanned+=1
                    if progress and scanned%100==0:progress(f"Segment {part_index} · {scanned:,} frames checked · {counts['samples']:,} crops saved")
                    ts=int(row["sensor_ns"]);seq=int(row["frame_id"])
                    if next_due is not None and ts<next_due:continue
                    counts["eligible_video_frames"]+=1
                    data=matcher.exact(seq,ts)
                    if data is None:
                        counts["unmatched_frames"]+=1;continue
                    counts["matched_frames"]+=1
                    w,h=m["source"]["resolution"]
                    candidates=[(i,f,crop_bounds(f.get("box"),w,h)) for i,f in enumerate(data.get("faces",[]))]
                    counts["detected_boxes"]+=len(candidates)
                    counts["small_or_invalid_boxes"]+=sum(box is None for _,_,box in candidates)
                    candidates=[(i,f,box) for i,f,box in candidates if box is not None]
                    if not candidates:continue
                    if shutil.disk_usage(session).free<(2*1024**3 if part_source else 512*1024**2):raise OSError("Disk reserve reached during face photo export")
                    next_due=ts+interval*1_000_000_000;counts["ticks"]+=1
                    src.seek(int(row["jpeg_offset"]));jpeg=src.read(int(row["jpeg_bytes"]))
                    with Image.open(io.BytesIO(jpeg)) as original:
                        if original.size!=(w,h):raise ValueError("Source dimensions do not match frame index")
                        image=original.convert("RGB")
                    sub=temp/part.name;sub.mkdir(exist_ok=True)
                    for i,f,box in candidates:
                        crop=image.crop(box);crop.thumbnail((512,512),Image.Resampling.LANCZOS)
                        name=f"frame_{seq:09}_face_{i:03}.jpg"
                        crop.save(sub/name,"JPEG",quality=90)
                        writer.writerow([part.name,seq,ts,i,f.get("track_id"),f.get("score"),*box,*crop.size,f"{part.name}/{name}"])
                        counts["samples"]+=1
    if progress:progress(f"Finalizing face dataset · {counts['samples']:,} crops saved")
    if not counts["samples"]:
        counts["empty_reason"]=("no archived source frames" if not counts["eligible_video_frames"] else "no matching analysis" if not counts["matched_frames"] else "no detected face boxes" if not counts["detected_boxes"] else "face boxes below minimum size or invalid")
    with (temp/"summary.json").open("x",encoding="utf-8") as f:json.dump(counts,f,indent=2)
    temp.rename(dest)
    return counts

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session",type=Path);ap.add_argument("--render",action="store_true")
    ap.add_argument("--render-preview",action="store_true");ap.add_argument("--face-samples",action="store_true")
    a=ap.parse_args()
    print("CSV:",export_csv(a.session))
    if a.render:print("Rendered:",render_session(a.session))
    if a.render_preview:print("Rendered preview:",render_session(a.session,"preview"))
    if a.face_samples:print("Face samples:",export_face_samples(a.session))
