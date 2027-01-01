"""Offline report generation from saved CSVs. No model inference or device access."""
import csv
import html
import json
import math
from pathlib import Path
from collections import defaultdict
from export_session import LABELS, COLORS, ACTIVITY, read_manifest, parts
from classroom_timeline import Timeline

PALETTE=("#168675","#4776b5","#d79c32","#b5637d","#7355ac","#557d91","#db6757")
def esc(x):return html.escape(str(x),quote=True)
def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8",newline="") as f:yield from csv.DictReader(f)

def number(x):
    try:
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError):return None

def timestamp(x):
    try:return int(x)
    except (TypeError,ValueError):return None

class Series:
    def __init__(self,origin=None,step=1):
        self.origin=origin;self.step=step;self.data=defaultdict(dict)
    def add(self,ts,values):
        if ts is None:return
        if self.origin is None:self.origin=ts
        k=max(0,int((ts-self.origin)//(self.step*1_000_000_000)))
        for key,value in values.items():
            n=number(value)
            if n is None:continue
            a=self.data[key].setdefault(k,[0.,0])
            a[0]+=n;a[1]+=1

def chart(path,title,series,keys,unit,colors=PALETTE):
    """Standalone SVG: gaps are missing samples, not interpolated values."""
    w,h=900,290;x0,y0,x1,y1=72,42,876,224
    available=[(key,{k:s/n for k,(s,n) in series.data.get(key,{}).items()}) for key in keys]
    all_values=[v for _,d in available for v in d.values()]
    high=max([0.]+all_values);low=min([0.]+all_values)
    if high<=low:high=low+1
    end=max([1]+[k for _,d in available for k in d])
    f=lambda x:format(x,".4g")
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>{esc(title)}</title>',
         '<rect width="900" height="290" rx="12" fill="white" stroke="#dbe3e2"/>',
         f'<g font-family="Segoe UI,Arial,sans-serif" fill="#182a30"><text x="22" y="25" font-size="15" font-weight="600">{esc(title)}</text>']
    for i in range(5):
        y=y1-(y1-y0)*i/4;val=low+(high-low)*i/4
        out.append(f'<path d="M{x0} {y}H{x1}" stroke="#e3eae8"/><text x="{x0-8}" y="{y+4}" text-anchor="end" font-size="11">{f(val)}</text>')
    out.append(f'<text x="14" y="{y0-6}" font-size="10" fill="#65767c">{esc(unit)}</text>')
    for i in range(5):
        x=x0+(x1-x0)*i/4;t=end*series.step*i/4
        out.append(f'<text x="{x}" y="{y1+17}" text-anchor="middle" font-size="11">{f(t/60) if end*series.step>=120 else f(t)}</text>')
    out.append(f'<text x="{(x0+x1)/2}" y="{y1+33}" text-anchor="middle" font-size="11" fill="#65767c">Elapsed {"minutes" if end*series.step>=120 else "seconds"} · {series.step}s bins</text>')
    for i,(key,values) in enumerate(available):
        color=colors[i%len(colors)];prev=None
        for k,v in sorted(values.items()):
            x=x0+(x1-x0)*k/end;y=y1-(y1-y0)*(v-low)/(high-low)
            if prev and k==prev[0]+1:out.append(f'<path d="M{prev[1]:.2f} {prev[2]:.2f}L{x:.2f} {y:.2f}" stroke="{color}" stroke-width="1.7" fill="none"/>')
            out.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="1.8" fill="{color}"/>');prev=(k,x,y)
        lx=22+i*124
        out.append(f'<rect x="{lx}" y="268" width="9" height="9" rx="2" fill="{color}"/><text x="{lx+14}" y="277" font-size="10">{esc(key if values else key+" (N/A)")}</text>')
    if not all_values:out.append('<text x="474" y="132" text-anchor="middle" fill="#65767c" font-size="15">No saved samples</text>')
    out.append('</g></svg>')
    path.write_text("".join(out),encoding="utf-8")

def generate_report(session,result_root,progress=None):
    session=Path(session);root=Path(result_root);manifest=read_manifest(session)
    data=session/"data";dest=root/"report";temp=root/"report.partial"
    if dest.is_dir():
        # Upgrade old reports without recreating raw files or existing MP4s.
        # A valid current report remains cached. An invalid directory is not overwritten.
        with (dest/"summary.json").open(encoding="utf-8") as f:previous=json.load(f)
        version=previous.get("report_schema",1)
        if not (dest/"index.html").is_file() or type(version) is not int or version<1:
            raise ValueError("Existing report is invalid; preserve or rename it before retry")
        if version>=2:return dest/"index.html"
    if temp.exists():raise ValueError("Partial report exists; preserve or rename report.partial before retry")
    temp.mkdir(parents=True);charts=temp/"charts";charts.mkdir()
    def say(x):
        if progress:progress(x)
    say("Reading session timelines")
    start=end=None;frames=0
    for r in rows(data/"frames.csv"):
        ts=timestamp(r.get("sensor_ns"))
        if ts is None:continue
        start=ts if start is None else min(start,ts);end=ts if end is None else max(end,ts);frames+=1
    duration=max(0,(end-start)/1e9) if start is not None else 0
    step=max(1,math.ceil(duration/360))
    timeline=Timeline(start,end,manifest.get('source',{}).get('archive_fps') or manifest.get('source',{}).get('fps') or 15)
    obs=Series(start,step);motion=Series(start,step);hardware=Series(None,step);stages=Series(None,step);latency=Series(start,step)
    tracks={};head_tracks={};summary=defaultdict(lambda:{"face_samples":0,"activity_samples":0,"expression_samples":0,"head_pose_samples":0})
    def track(k):
        if k not in tracks:tracks[k]=(Series(start,step),Series(start,step))
        return tracks[k]
    for r in rows(data/"observations.csv"):
        timeline.observation(r)
        obs.add(timestamp(r.get("sensor_ns")),{"Faces":r.get("face_count"),"Poses":r.get("pose_count"),"Mesh":r.get("mesh_accepted")})
    for r in rows(data/"faces.csv"):
        if r.get("track_id"):summary[r["track_id"]]["face_samples"]+=1
    for r in rows(data/"facial_motion.csv"):
        timeline.activity(r)
        k=r.get("track_id")
        if k:
            summary[k]["activity_samples"]+=1
            track(k)[0].add(timestamp(r.get("sensor_ns")),dict(zip(("Motion","Eye opening","Mouth opening"),[r.get(a) for a in ACTIVITY])))
    for r in rows(data/"expression_scores.csv"):
        timeline.expression(r)
        k=r.get("track_id")
        if k:
            summary[k]["expression_samples"]+=1
            track(k)[1].add(timestamp(r.get("sensor_ns")),{a:r.get(a) for a in LABELS})
    for r in rows(data/"head_pose.csv"):
        k=r.get("track_id")
        if k and r.get("status")=="ok":
            summary[k]["head_pose_samples"]+=1
            if k not in head_tracks:head_tracks[k]=Series(start,step)
            head_tracks[k].add(timestamp(r.get("sensor_ns")),{a:r.get(a.lower()+"_deg") for a in ("Pitch","Yaw","Roll")})
    for r in rows(data/"telemetry.csv"):
        ts=timestamp(r.get("published_monotonic_ns"))
        vals={"CPU":r.get("cpu_avg_30_samples"),"Temperature":r.get("temperature_c"),**{f"CPU {i}":r.get(f"cpu{i}") for i in range(4)}}
        ram=number(r.get("ram_used_mib"));net=number(r.get("ethernet_total_bps"))
        vals.update({"RAM":ram/1024 if ram is not None else None,"Ethernet":net/1e6 if net is not None else None})
        hardware.add(ts,vals)
    for r in rows(data/"stages.csv"):
        if r.get("stage") in ("capture","hailo","preview","expression"):
            stages.add(timestamp(r.get("published_monotonic_ns")),{r["stage"]:r.get("fps")})
    for r in rows(data/"pipeline_latency.csv"):
        if r.get("stage") in ("total","pose_infer","face_infer","mesh_infer"):
            latency.add(timestamp(r.get("sensor_ns")),{r["stage"]:r.get("p95_ms")})
    import gzip
    grid=[[0.,0] for _ in range(18*32)]
    p=data/"motion_heatmap.csv.gz"
    if p.is_file():
        with gzip.open(p,"rt",encoding="utf-8",newline="") as f:
            for r in csv.DictReader(f):
                v=number(r.get("changed_fraction"))
                motion.add(timestamp(r.get("sensor_ns")),{"Changed pixels":None if v is None else v*100})
                values=[number(r.get(f"cell_{i//32}_{i%32}")) for i in range(len(grid))]
                timeline.movement(r,values)
                for g,value in zip(grid,values):
                    if value is not None:g[0]+=value;g[1]+=1
    say("Generating charts and track summaries")
    blocks=[]
    def make(name,title,series,keys,unit,colors=PALETTE):
        chart(charts/(name+".svg"),title,series,keys,unit,colors)
        return f'<img src="charts/{name}.svg" alt="{esc(title)}">'
    for spec in (
        ("observations","Detection observations",obs,["Faces","Poses","Mesh"],"count"),
        ("motion","Image-space motion",motion,["Changed pixels"],"%"),
        ("fps","Pipeline throughput",stages,["capture","hailo","preview","expression"],"Hz"),
        ("cpu","Edge CPU usage",hardware,["CPU"],"%"),
        ("cores","Edge CPU per core",hardware,["CPU 0","CPU 1","CPU 2","CPU 3"],"%"),
        ("latency","AI pipeline latency P95",latency,["total","pose_infer","face_infer","mesh_infer"],"ms"),
        ("temperature","Edge temperature",hardware,["Temperature"],"°C"),
        ("ram","Edge RAM",hardware,["RAM"],"GiB"),
        ("ethernet","Ethernet traffic",hardware,["Ethernet"],"Mbps")):
        blocks.append(make(*spec))
    # Average spatial motion across sampled grids, not a map of emotion or attention.
    vals=[g[0]/g[1] if g[1] else None for g in grid]
    peak=max([v for v in vals if v is not None]+[0.])
    cells=[]
    for i,v in enumerate(vals):
        t=max(0,min(1,v/peak)) if v is not None and peak>0 else 0
        color=f"rgb({round(20+235*t)},{round(65+105*t)},{round(73-30*t)})" if v is not None else "#e9eeed"
        cells.append(f'<rect x="{26+(i%32)*26.5}" y="{40+(i//32)*12}" width="26" height="11.5" fill="{color}"/>')
    heat='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 290"><rect width="900" height="290" rx="12" fill="white" stroke="#dbe3e2"/><g font-family="Arial,sans-serif" fill="#182a30"><text x="22" y="25" font-size="15" font-weight="600">Mean spatial motion · 32 × 18 grid</text>'+''.join(cells)+f'<text x="26" y="278" font-size="11">{"No saved grid samples" if all(v is None for v in vals) else "Relative intensity · peak mean "+format(peak,".3g")+" · no identity or emotional inference"}</text></g></svg>'
    (charts/"spatial_motion.svg").write_text(heat,encoding="utf-8")
    blocks.append('<img src="charts/spatial_motion.svg" alt="Mean spatial motion">')
    tracks_html=[]
    with (temp/"track_summary.csv").open("x",encoding="utf-8",newline="") as f:
        writer=csv.writer(f);writer.writerow(["temporary_track_id","face_observations","activity_samples","expression_samples","head_pose_samples"])
        for i,k in enumerate(sorted(summary),1):
            s=summary[k];writer.writerow([k,*s.values()])
            a,b=track(k)
            tracks_html.append(f'<details><summary>Track {esc(k)} · {s["face_samples"]:,} face observations</summary><div class="grid">'+
                make(f"track_{i:04d}_activity",f"Track {k} · facial geometry",a,["Motion","Eye opening","Mouth opening"],"mixed % / %/s")+
                make(f"track_{i:04d}_expression",f"Track {k} · experimental scores",b,list(LABELS),"model score",COLORS)+(make(f"track_{i:04d}_head_pose",f"Track {k} · estimated head orientation",head_tracks[k],["Pitch","Yaw","Roll"],"degrees") if k in head_tracks else "")+"</div></details>")
    say("Preparing minute heatmaps and audio timeline")
    minute_stats,minute_html=timeline.finish(session,manifest,temp,progress)
    audio=minute_stats["audio_segments"]
    stats=dict(report_schema=2,session_id=manifest.get("session_id"),source_frames=frames,source_span_s=duration,
               chart_bin_s=step,segments=len(manifest["parts"]),temporary_track_ids=len(summary),
               missing_history_events=manifest.get("history_missing",0),**minute_stats)
    (temp/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    source_links="".join(f'<li><a href="../../{esc(p.name)}/clean_4k.mkv">{esc(p.name)} · original video</a></li>' for p in parts(session,manifest) if (p/"clean_4k.mkv").is_file())
    page=f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>MicroVision session report</title>
<style>body{{font:14px/1.5 'Segoe UI',Arial,sans-serif;color:#182a30;background:#f4f7f6;max-width:1320px;margin:auto;padding:28px}}h1,h2{{margin:.5em 0}}a{{color:#168675}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:12px}}img{{width:100%;display:block}}.stats{{display:flex;flex-wrap:wrap;gap:12px}}.stats div,details{{background:white;border:1px solid #dbe3e2;border-radius:10px;padding:14px;margin:6px 0}}.stats b{{display:block;font-size:22px;color:#168675}}summary{{cursor:pointer;font-weight:600}}.timeline{{overflow-x:auto;display:grid;gap:12px;margin:12px 0}}.timeline img{{width:100%;min-width:760px}}.minute-links{{padding:12px;line-height:2}}</style>
<h1>JR-CORE MicroVision · Session report</h1><p>{esc(stats["session_id"])} · offline analysis of saved observations</p>
<div class="stats"><div>Source frames<b>{frames:,}</b></div><div>Source span<b>{duration/60:.2f} min</b></div><div>Segments<b>{stats["segments"]}</b></div><div>Temporary track IDs<b>{len(summary)}</b></div><div>Missing events<b>{stats["missing_history_events"]}</b></div><div>Audio sidecars<b>{len(audio)}</b></div></div>
<p><a href="../../data/">Full CSV dataset</a> · <a href="track_summary.csv">Track summary CSV</a> · <a href="summary.json">Session summary JSON</a> · <a href="../rendered/">Annotated video folder</a></p>
<p>Plots average saved samples in {step}s bins; missing values are not zeros. Visual timelines use the source sensor clock; system telemetry and stages each use their own first published timestamp as zero. Head orientation is camera-relative and approximate unless a matching calibration was loaded; generic face geometry remains an estimate. It is not gaze or attention. Track IDs are temporary observations, not unique people. Expression scores are experimental visual model outputs, not a measurement of internal emotions, attention or performance.</p>
{minute_html}<h2>Session overview</h2><div class="grid">{''.join(blocks)}</div><h2>Per-track observations</h2>{''.join(tracks_html) or '<p>No tracked faces recorded.</p>'}<h2>Original video</h2><ul>{source_links}</ul></html>"""
    (temp/"index.html").write_text(page,encoding="utf-8")
    backup=None
    if dest.is_dir():
        index=1
        while (root/f"report_previous_{index:03d}").exists():index+=1
        backup=root/f"report_previous_{index:03d}"
        dest.rename(backup)
    try:temp.rename(dest)
    except Exception:
        if backup is not None and not dest.exists():backup.rename(dest)
        raise
    return dest/"index.html"
