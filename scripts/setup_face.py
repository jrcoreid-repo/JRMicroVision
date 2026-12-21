"""Prepare the pinned YuNet detector, optionally preflight face inference on blank pixels."""
import argparse
import hashlib
from pathlib import Path
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
URL=("https://media.githubusercontent.com/media/opencv/opencv_zoo/"
     "48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet/"
     "face_detection_yunet_2023mar.onnx")
SHA="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
PATH=ROOT/"models/face_detection_yunet_2023mar.onnx"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--preflight",action="store_true",help="Check output and providers using only blank synthetic pixels")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--quality",choices=["lightweight","balanced","performance"],default="performance")
    a=p.parse_args()
    PATH.parent.mkdir(exist_ok=True)
    if not PATH.is_file() or digest(PATH)!=SHA:
        tmp=PATH.with_suffix(".download")
        try:
            print("Downloading pinned YuNet detector weights")
            urllib.request.urlretrieve(URL,tmp)
            if digest(tmp)!=SHA:raise RuntimeError("YuNet checksum mismatch; not installing")
            tmp.replace(PATH)
        finally:
            tmp.unlink(missing_ok=True)
    print("YuNet verified:",PATH)
    if a.preflight:
        import onnxruntime as ort
        if not hasattr(ort,"disable_telemetry_events"):
            raise RuntimeError("ORT telemetry opt-out unavailable")
        ort.disable_telemetry_events()
        if a.device=="cuda" and hasattr(ort,"preload_dlls"):
            ort.preload_dlls(directory="")
        from microvision.face import FaceBackend
        backend=FaceBackend(a.device,a.quality)
        backend.preflight()
        print("Face landmark model preflight passed (106 points); providers:",backend.providers)
        print("Synthetic blank pixels only; NOT accuracy or performance benchmark.")

if __name__=="__main__":main()
