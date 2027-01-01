#!/usr/bin/env python3
"""Read local engine telemetry; no video, identities, landmark arrays or file writes."""
import argparse
import json
import statistics
import time
from urllib.request import urlopen


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url",default="http://10.77.0.2:8000")
    p.add_argument("--seconds",type=float,default=60)
    p.add_argument("--expected-faces",type=int,default=None,help="Manual scene count, not annotated ground truth")
    a=p.parse_args()
    if not 5<=a.seconds<=600 or (a.expected_faces is not None and a.expected_faces<0):
        p.error("Seconds must be 5–600 and face count nonnegative")
    end=time.monotonic()+a.seconds
    first=last=None
    samples=[]
    last_frame=-1
    while time.monotonic()<end:
        with urlopen(a.url.rstrip("/")+"/status",timeout=3) as r:
            s=json.load(r)
        if "sample_monotonic_s" not in s:
            raise SystemExit("Need running edge-v0.3.4 telemetry (after startup).")
        if first is None: first=s
        if last is not None and s["sample_monotonic_s"]<last["sample_monotonic_s"]:
            raise SystemExit("Engine restarted during benchmark")
        last=s
        analysis=s.get("analysis") or {}
        detection=analysis.get("face_detection")
        if detection is not None and analysis.get("frame_id")!=last_frame:
            last_frame=analysis["frame_id"]
            mesh=analysis.get("mesh_counts") or {}
            samples.append((detection,mesh))
        time.sleep(.45)
    dt=last["sample_monotonic_s"]-first["sample_monotonic_s"]
    if dt<=0: raise SystemExit("No fresh telemetry")
    print(f'{last["version"]} | {dt:.1f}s | pacing={last["ai_pacing"]} | input={last["detector_preprocess"]} | grid={last["face_grid"]}')
    for name,b in last["stages"].items():
        f=first["stages"][name]
        if b["count"]<f["count"] or b["skipped"]<f["skipped"]:
            raise SystemExit("Engine counters reset during benchmark")
        print(f'{name:9s} {(b["count"]-f["count"])/dt:6.2f} Hz | skipped delta {b["skipped"]-f["skipped"]}')
    if last.get("expression_enabled"):
        exp=last.get("expression") or {}
        print("Expression experiment:",exp.get("state","starting"),"|",exp.get("counts") or {})
        if exp.get("error"):print("Expression model error:",exp["error"])
    if not samples: return
    counts=[d["merged_count"] for d,_ in samples]
    global_counts=[d["global_count"] for d,_ in samples]
    print(f'Sampled unique analysis frames (not every frame): {len(samples)}')
    print(f'Global face count min/median/max: {min(global_counts)}/{statistics.median(global_counts):g}/{max(global_counts)}')
    print(f'Final face count min/median/max: {min(counts)}/{statistics.median(counts):g}/{max(counts)}')
    if a.expected_faces is not None:
        print(f'Exact-count match (not recall/precision): {sum(n==a.expected_faces for n in counts)}/{len(counts)}')
    print('Sampled mesh accepted/attempted:',sum(m.get("accepted",0) for _,m in samples),'/',sum(m.get("attempted",0) for _,m in samples))
    print('Tile-expired samples:',sum(d["tile_expired"] for d,_ in samples))
    print('Latest face short sides in 4K pixels:',samples[-1][0]["source_face_min_px"])
    print('Latest 120-frame timings (ms):')
    for k,v in (last.get("analysis") or {}).get("rolling_ms",{}).items():
        if k in ("preprocess","face_infer","pose_infer","mesh_preprocess","mesh_prepare_wait","mesh_infer","tile_preprocess","face_activity","total"):
            print(f'  {k:20s} mean {v["mean"]:7.2f}  p95 {v["p95"]:7.2f}')


if __name__=="__main__": main()
