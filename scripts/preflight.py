"""Explicit model download/warm-up on synthetic pixels; no classroom data."""
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",choices=["rtmo","rtmpose","wholebody"],default="rtmo")
    p.add_argument("--quality",choices=["lightweight","balanced","performance"],default="balanced")
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    a=p.parse_args()
    from microvision.backend import PoseBackend
    backend=PoseBackend(a.device,a.model,a.quality,.35)
    detections=backend.infer(np.zeros((720,1280,3),dtype=np.uint8))
    print("Preflight passed: model session created and synthetic frame processed.")
    print("Providers:",backend.providers,"detections:",len(detections))
    print("This is NOT a performance or accuracy benchmark. No classroom video was read.")
if __name__=="__main__":
    main()
