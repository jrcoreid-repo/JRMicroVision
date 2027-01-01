"""Minute-level observed activity and timestamped PCM summaries (offline only)."""
import csv
import gzip
import html
import math
import wave
import sys
from array import array
from collections import defaultdict
from pathlib import Path
from export_session import LABELS,ACTIVITY,audio_info,parts

NS=1_000_000_000
MINUTE=60*NS
def esc(v):return html.escape(str(v),quote=True)
def num(v):
    try:
        n=float(v);return n if math.isfinite(n) else None
    except (ValueError,TypeError):return None
def stamp(v):
    try:return int(v)
    except (TypeError,ValueError):return None
def csv_rows(p):
    if p.is_file():
        with p.open(encoding="utf-8",newline="") as f:yield from csv.DictReader(f)
def dbfs(n):
    # Genuine digital silence has no finite dBFS value.
    return 20*math.log10(n) if n>0 else None
def mean(pair):return pair[0]/pair[1] if pair[1] else None
def acc(pair,value):
    if value is not None:pair[0]+=value;pair[1]+=1

class Minute:
    def __init__(self):
        self.values=defaultdict(lambda:[0.,0]);self.expressions={};self.expr_samples=0
        self.obs=0;self.frames=0;self.motion=0;self.activity=0;self.grid=None;self.grid_samples=0
        self.audio_count=0;self.audio_sq=0;self.audio_peak=0;self.clips=0
    def add(self,name,value):acc(self.values[name],num(value))
    def row(self):
        # Per-track sample means, then equal weight for observed temporary tracks.
        expr=[sum(v[i]/n for v,n in self.expressions.values())/len(self.expressions) if self.expressions else None for i in range(len(LABELS))]
        return [self.frames,self.obs,self.motion,self.activity,self.expr_samples,len(self.expressions),
                mean(self.values["faces"]),mean(self.values["poses"]),mean(self.values["movement"]),
                mean(self.values["facial_motion"]),*expr,self.audio_count,
                dbfs(math.sqrt(self.audio_sq/self.audio_count)/32768) if self.audio_count else None,
                dbfs(self.audio_peak/32768) if self.audio_count else None,self.clips if self.audio_count else None,
                self.grid_samples]

FIELDS=["archived_frames","analysis_observations","motion_samples","facial_motion_samples","expression_samples",
        "expression_temp_tracks","mean_face_count","mean_pose_count","mean_changed_pixels_pct","mean_facial_motion_pct_eye_distance_s",
        *["mean_visual_score_"+x.lower() for x in LABELS],"audio_scalar_samples","audio_rms_dbfs","audio_peak_dbfs","audio_clipped_samples","spatial_grid_samples"]

class Timeline:
    def __init__(self,start,end,fps):
        self.start=start;self.end=(end+round(NS/max(1,fps))) if end is not None else None
        self.minutes=defaultdict(Minute)
    def minute(self,ts):
        if self.start is None or ts is None or not self.start<=ts<self.end:return None
        return self.minutes[(ts-self.start)//MINUTE]
    def observation(self,r):
        m=self.minute(stamp(r.get("sensor_ns")))
        if m:
            m.obs+=1;m.add("faces",r.get("face_count"));m.add("poses",r.get("pose_count"))
    def activity(self,r):
        m=self.minute(stamp(r.get("sensor_ns")));v=num(r.get(ACTIVITY[0]))
        if m and v is not None:m.activity+=1;m.add("facial_motion",v)
    def expression(self,r):
        m=self.minute(stamp(r.get("sensor_ns")));track=r.get("track_id")
        scores=[num(r.get(k)) for k in LABELS]
        if not m or not track or any(v is None or not 0<=v<=1 for v in scores) or abs(sum(scores)-1)>.02:return
        values,n=m.expressions.setdefault(track,([0.]*len(LABELS),0))
        for i,v in enumerate(scores):values[i]+=v
        m.expressions[track]=(values,n+1);m.expr_samples+=1
    def movement(self,r,vals):
        m=self.minute(stamp(r.get("sensor_ns")))
        if m is None:return
        v=num(r.get("changed_fraction"))
        if v is not None:m.motion+=1;m.add("movement",100*v)
        if any(v is not None for v in vals):
            if m.grid is None:m.grid=[[0.,0] for _ in vals]
            m.grid_samples+=1
            for a,v in zip(m.grid,vals):acc(a,v)
    def audio(self,session,manifest,report,progress=None):
        """Read each contiguous, explicitly timestamped PCM16 sidecar in chunks.
        No FFT, speech processing, calibration, resampling or synthetic silence.
        Scalar samples combine channels; timestamps use the nominal WAV sample rate.
        """
        envelopes=defaultdict(lambda:[32767,-32768,0])
        # Charts downsample by bin width; the CSV retains one-second block detail.
        span=max(0,(self.end-self.start)/NS) if self.start is not None else 0
        plot_step=max(1,math.ceil(span/850));audio=[];gain_events=[]
        level_fields=["part","first_sample_index","start_sensor_ns","elapsed_s","sample_frames","sample_rate_hz","channels",
                      "min_pcm","max_pcm","rms_dbfs","peak_dbfs","clipped_scalar_samples","silence","clock_mapping"]
        gain_fields=["part","sensor_ns","elapsed_s","input_gain_db","software_gain_db","status"]
        with (report/"audio_levels.csv").open("x",encoding="utf-8",newline="") as f:
            wr=csv.writer(f);wr.writerow(level_fields)
            for part in parts(session,manifest):
                info=audio_info(part)
                if info is None:continue
                if progress:progress(part.name+" · reading audio waveform")
                entry=dict(part=part.name,**info)
                with wave.open(str(part/"audio.wav"),"rb") as wav:
                    entry["sample_width_bits"]=wav.getsampwidth()*8
                    entry["sample_frames"]=wav.getnframes()
                    if wav.getsampwidth()!=2:
                        entry["waveform_status"]="unsupported_pcm_width";audio.append(entry);continue
                    rate=wav.getframerate();ch=wav.getnchannels();index=0;total=wav.getnframes();t0=info["start_sensor_ns"]
                    while index<total:
                        ts=t0+(index*NS)//rate
                        # Split at source-relative second boundaries, also including
                        # the first and last archived-frame span boundaries.
                        origin=self.start if self.start is not None else t0
                        boundary=origin+((ts-origin)//NS+1)*NS
                        if self.end is not None and ts<self.end<boundary:boundary=self.end
                        n=max(1,min(rate,total-index,((boundary-t0)*rate+NS-1)//NS-index))
                        raw=wav.readframes(n)
                        if len(raw)!=n*ch*2:raise ValueError(f"{part.name}: truncated PCM data")
                        a=array("h");a.frombytes(raw)
                        if sys.byteorder!="little":a.byteswap()
                        lo,hi=min(a),max(a);peak=max(abs(lo),abs(hi));sq=sum(x*x for x in a)
                        clips=a.count(-32768)+a.count(32767)
                        elapsed=(ts-self.start)/NS if self.start is not None else None
                        wr.writerow([part.name,index,ts,elapsed,n,rate,ch,lo,hi,dbfs(math.sqrt(sq/len(a))/32768),dbfs(peak/32768),clips,int(peak==0),"nominal_rate_sidecar"])
                        m=self.minute(ts)
                        if m:
                            m.audio_count+=len(a);m.audio_sq+=sq;m.audio_peak=max(m.audio_peak,peak);m.clips+=clips
                            k=int(elapsed//plot_step);b=envelopes[k];b[0]=min(b[0],lo);b[1]=max(b[1],hi);b[2]+=len(a)
                        index+=n
                    entry["waveform_status"]="derived_nominal_clock";audio.append(entry)
                # Forward-compatible applied gain events. No values inferred from signal amplitude.
                for r in csv_rows(part/"audio_controls.csv"):
                    ts=stamp(r.get("sensor_ns"));a=num(r.get("input_gain_db"));b=num(r.get("software_gain_db"))
                    if ts is not None and r.get("status")=="applied" and (a is not None or b is not None):
                        gain_events.append([part.name,ts,(ts-self.start)/NS if self.start is not None else None,a,b,"applied"])
        with (report/"audio_gain.csv").open("x",encoding="utf-8",newline="") as f:
            wr=csv.writer(f);wr.writerow(gain_fields);wr.writerows(gain_events)
        return audio,envelopes,plot_step,gain_events
    def finish(self,session,manifest,report,progress=None):
        if self.start is not None:
            for r in csv_rows(session/"data/frames.csv"):
                m=self.minute(stamp(r.get("sensor_ns")))
                if m:m.frames+=1
        audio,waveforms,plot_step,gain_events=self.audio(session,manifest,report,progress)
        count=math.ceil((self.end-self.start)/MINUTE) if self.start is not None else 0
        values=[self.minutes[k].row() for k in range(count)]
        with (report/"classroom_minutes.csv").open("x",encoding="utf-8",newline="") as f:
            wr=csv.writer(f);wr.writerow(["minute","start_elapsed_s","end_elapsed_s"]+FIELDS)
            for k,v in enumerate(values):wr.writerow([k+1,k*60,min((k+1)*60,(self.end-self.start)/NS),*v])
        with gzip.open(report/"spatial_motion_minutes.csv.gz","xt",encoding="utf-8",newline="") as f:
            wr=csv.writer(f);wr.writerow(["minute","grid_samples"]+[f"cell_{y}_{x}" for y in range(18) for x in range(32)])
            for k in range(count):
                m=self.minutes[k]
                wr.writerow([k+1,m.grid_samples]+([mean(p) for p in m.grid] if m.grid else [None]*576))
        charts=report/"charts"
        # Common minute axis, fixed score scale and transparent missing data.
        lookups={name:i for i,name in enumerate(FIELDS)}
        def metric(name):return [v[lookups[name]] for v in values]
        heatmap(charts/"classroom_motion_timeline.svg","Observed movement by minute",
                [("Changed pixels (%)",metric("mean_changed_pixels_pct"),100),
                 ("Facial motion (% eye dist./s)",metric("mean_facial_motion_pct_eye_distance_s"),None)])
        heatmap(charts/"classroom_expression_timeline.svg","Visual expression model scores by minute",
                [(x,metric("mean_visual_score_"+x.lower()),1) for x in LABELS])
        heatmap(charts/"classroom_coverage.svg","Observation coverage by minute",
                [("Archive frames",metric("archived_frames"),None),("Analysis frames",metric("analysis_observations"),None),
                 ("Motion samples",metric("motion_samples"),None),("Expression samples",metric("expression_samples"),None),
                 ("Expression tracks",metric("expression_temp_tracks"),None)])
        span=(self.end-self.start)/NS if self.start is not None else 0
        waveform_chart(charts/"audio_waveform.svg",waveforms,plot_step,span)
        level_chart(charts/"audio_levels.svg",values,span)
        gain_chart(charts/"audio_gain.svg",gain_events,span)
        # Per-minute room map shares one scale across the entire session.
        peak=max([0.]+[mean(a) for m in self.minutes.values() if m.grid for a in m.grid if a[1]])
        spatial_links=[]
        for k,m in sorted(self.minutes.items()):
            if m.grid is None:continue
            name=f"spatial_minute_{k+1:04d}.svg"
            cell=[mean(v) for v in m.grid]
            rectangles=[]
            for i,v in enumerate(cell):
                color=shade(v,peak) if v is not None else "#e5e9e8"
                rectangles.append(f'<rect x="{18+i%32*27}" y="{40+i//32*12}" width="26.5" height="11.5" fill="{color}"/>')
            (charts/name).write_text(svg(900,280,f"Minute {k+1} · mean sampled image-space motion",''.join(rectangles)+f'<text x="18" y="270" font-size="11">{m.grid_samples} grids · shared session scale 0–{peak:.4g} · gray: missing</text>'),encoding="utf-8")
            spatial_links.append(f'<a href="charts/{name}">Minute {k+1:02d}</a>')
        tiles=''.join(f'<img src="charts/{n}.svg" alt="{alt}">' for n,alt in (("classroom_motion_timeline","Minute motion heatmap"),("classroom_expression_timeline","Minute expression score heatmap"),("classroom_coverage","Observation coverage")))
        audio_note=("PCM16 waveform and levels from timestamped WAV sidecars using nominal sample clock; hardware alignment/drift not validated." if any(a["waveform_status"]=="derived_nominal_clock" for a in audio) else "No supported, timestamped PCM16 audio was recorded; plots are unavailable.")
        html_block=f"""<h2>Classroom timeline</h2><p>Minute 1 starts at the first archived frame. Movement is image-space change or measured facial geometry, not attention. Expression values are experimental normalized visual-class model scores, averaged within each observed temporary track and then across tracks. They are not percentages of students or internal emotional states. Gray means missing. The coverage plot shows how many observations support each bin.</p>
<p><a href="classroom_minutes.csv">Minute summary CSV</a> · <a href="spatial_motion_minutes.csv.gz">Minute spatial-grid CSV (gzip)</a></p><div class="timeline">{tiles}</div>
<details><summary>Room spatial motion maps by minute</summary><div class="minute-links">{' · '.join(spatial_links) or 'No saved spatial grids'}</div></details>
<h2>Audio timeline</h2><p>{audio_note} Gain events are shown only if confirmed applied logs exist. Silent recorded samples are distinct from missing audio. <a href="audio_levels.csv">Audio level CSV</a> · <a href="audio_gain.csv">Applied gain CSV</a></p><div class="timeline"><img src="charts/audio_waveform.svg" alt="Audio waveform"><img src="charts/audio_levels.svg" alt="Audio level per minute"><img src="charts/audio_gain.svg" alt="Audio gain events"></div>"""
        return dict(audio_segments=audio,minute_bins=count,confirmed_gain_events=len(gain_events)),html_block

def shade(value,high):
    if value is None:return "#e5e9e8"
    t=max(0,min(1,value/high)) if high>0 else 0
    return f"rgb({round(239-220*t)},{round(248-122*t)},{round(245-109*t)})"
def svg(w,h,title,body):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>{esc(title)}</title><rect width="{w}" height="{h}" rx="10" fill="white" stroke="#dbe3e2"/><g font-family="Segoe UI,Arial,sans-serif" fill="#182a30"><text x="15" y="24" font-weight="600" font-size="15">{esc(title)}</text>{body}</g></svg>'
def heatmap(path,title,series):
    n=max([len(v) for _,v,_ in series]+[1]);w=max(900,228+n*16);h=80+len(series)*27
    cell=(w-240)/max(1,n);body=[]
    for j,(name,vals,high) in enumerate(series):
        if high is None:high=max([0.]+[v for v in vals if v is not None])
        y=42+j*27;body.append(f'<text x="12" y="{y+15}" font-size="11">{esc(name)} · {high:.3g} max</text>')
        for k,v in enumerate(vals):
            body.append(f'<rect x="{224+k*cell:.2f}" y="{y}" width="{max(.2,cell-1):.2f}" height="23" rx="1" fill="{shade(v,high)}"><title>Minute {k+1}: {("no data" if v is None else format(v,".5g"))}</title></rect>')
    if not any(vals for _,vals,_ in series):body.append('<text x="520" y="56" text-anchor="middle" font-size="11" fill="#65767c">No archived timeline</text>')
    for k in range(n):
        if k==0 or k==n-1 or (k+1)%max(5,math.ceil(n/18))==0:
            body.append(f'<text x="{224+(k+.5)*cell:.2f}" y="{h-19}" text-anchor="middle" font-size="10">{k+1}</text>')
    body.append(f'<text x="225" y="{h-5}" font-size="10" fill="#65767c">Minute · pale to dark: low to high · gray: missing</text>')
    path.write_text(svg(w,h,title,''.join(body)),encoding="utf-8")
def waveform_chart(path,env,step,span):
    w,h=900,210;left,right=48,880;mid=105;scale=60
    body=['<path d="M48 105 H880" stroke="#aabfb9"/>']
    if env:
        for k,(lo,hi,_) in sorted(env.items()):
            x=left+(right-left)*min(1,(k+.5)*step/max(1,span))
            body.append(f'<path d="M{x:.2f} {mid-hi/32768*scale:.2f}V{mid-lo/32768*scale:.2f}" stroke="#168675" stroke-width="1.5" stroke-linecap="round"/>')
    else:body.append('<text x="464" y="98" text-anchor="middle" fill="#65767c">No recorded waveform</text>')
    body.extend(time_axis(left,right,span,185))
    path.write_text(svg(w,h,"Audio waveform · min/max PCM envelope",''.join(body)),encoding="utf-8")
def time_axis(left,right,span,y):
    return [f'<text x="{left+(right-left)*i/4:.1f}" y="{y}" text-anchor="middle" font-size="11">{span*i/240:.2f} min</text>' for i in range(5)]
def gain_chart(path,events,span):
    points=[(r[2],v,c) for r in events if r[2] is not None and 0<=r[2]<=span for v,c in ((r[3],"#168675"),(r[4],"#4388c9")) if v is not None]
    high=max([1.]+[v for _,v,_ in points]);low=min([-1.]+[v for _,v,_ in points]);body=[]
    for t,v,c in points:
        x=48+832*t/max(1,span);y=154-108*(v-low)/(high-low)
        body.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{c}"><title>{v:g} dB at {t:.3f}s</title></circle>')
    if not points:body.append('<text x="464" y="100" text-anchor="middle" fill="#65767c">No confirmed gain events saved</text>')
    else:body.append(f'<text x="48" y="40" font-size="10">{low:g} to {high:g} dB · green: input · blue: software · confirmed events only</text>')
    body.extend(time_axis(48,880,span,185))
    path.write_text(svg(900,210,"Audio gain · confirmed changes",''.join(body)),encoding="utf-8")

def level_chart(path,values,span):
    left,right=48,880;top,bottom=42,154;floor=-60;body=[]
    for d in (-60,-45,-30,-15,0):
        y=bottom-(d-floor)*112/(-floor)
        body.append(f'<path d="M{left} {y}H{right}" stroke="#e3eae8"/><text x="40" y="{y+4}" text-anchor="end" font-size="10">{d}</text>')
    count=FIELDS.index("audio_scalar_samples")
    seen=False
    for field,color in (("audio_rms_dbfs","#168675"),("audio_peak_dbfs","#d6ab37")):
        idx=FIELDS.index(field);prev=None
        for k,row in enumerate(values):
            if not row[count]:prev=None;continue
            n=floor if row[idx] is None else max(floor,min(0,row[idx]))
            t=(k*60+min((k+1)*60,span))/2
            x=left+(right-left)*t/max(1,span);y=bottom-(n-floor)*112/(-floor)
            if prev and k==prev[0]+1:body.append(f'<path d="M{prev[1]:.2f} {prev[2]:.2f}L{x:.2f} {y:.2f}" stroke="{color}" stroke-width="1.6" fill="none"/>')
            body.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.6" fill="{color}"/>')
            prev=(k,x,y);seen=True
    if not seen:body.append('<text x="464" y="100" text-anchor="middle" fill="#65767c">No recorded audio levels</text>')
    body.append('<text x="48" y="171" font-size="10" fill="#65767c">dBFS · green: RMS · amber: peak · -60 dBFS display floor; gaps: no recorded samples</text>')
    body.extend(time_axis(left,right,span,195))
    path.write_text(svg(900,210,"Audio levels by minute",''.join(body)),encoding="utf-8")
