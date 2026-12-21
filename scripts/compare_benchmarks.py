"""Compare existing real-run benchmark JSON without launching GPU jobs."""
import argparse, json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",help="Output directories or benchmark.json files")
    args=p.parse_args()
    rows=[]
    for name in args.runs:
        path=Path(name)
        if path.is_dir(): path/= "benchmark.json"
        data=json.loads(path.read_text())
        if data["synthetic_smoke_test"]:
            raise SystemExit(f"Refusing to compare smoke-test throughput: {path}")
        rows.append((str(path.parent),data))
    source_keys={(r["source_file"],tuple(r["source_resolution"]),r["source_fps"],r["frames_processed"],r.get("source_sha256")) for _,r in rows}
    if len(source_keys)>1:
        raise SystemExit("Run comparison requires identical source clip, frame count and FPS.")
    if any(r.get("source_sha256") is None for _,r in rows):
        print("Warning: session predates input SHA-256 provenance; verify clip equality yourself.")
    print(f"{'RUN':<28} {'MODEL':<12} {'QUALITY':<12} {'FPS':>8} {'RTx':>8} {'P95 ms':>9} {'MAX IDs':>8}")
    for name,r in rows:
        cfg=r["config"]
        print(f"{Path(name).name:<28} {cfg['model']:<12} {cfg['quality']:<12} {r['processing_fps']:8.2f} {r['throughput_realtime_factor']:8.2f} {r['inference_ms_p95']:9.2f} {r['max_simultaneous_tracks']:8d}")
    print("Compare quality, missed detections and ID switches manually; throughput alone is insufficient.")

if __name__=="__main__":
    main()
