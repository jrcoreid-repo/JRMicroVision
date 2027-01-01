#!/usr/bin/env python3
"""Developer-side local smoke test for the pinned CPU visual-expression model."""
import argparse
import statistics
import time
import numpy as np
from expression import MODEL,verify_model,normalize_scores
from workers import configure_opencv


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=MODEL)
    p.add_argument("--iterations",type=int,default=10)
    p.add_argument("--score-mode",choices=["auto","logits","probabilities"],default="auto")
    a=p.parse_args()
    if not 1<=a.iterations<=100:p.error("iterations must be 1–100")
    verify_model(a.model)
    cv2=configure_opencv(1)
    net=cv2.dnn.readNetFromONNX(a.model)
    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
    blob=np.zeros((1,3,112,112),np.float32)
    samples=[]
    mode=a.score_mode
    for i in range(a.iterations+1):
        start=time.perf_counter()
        net.setInput(blob,"data")
        out=net.forward("label")
        _,mode=normalize_scores(out,mode)
        if i:samples.append((time.perf_counter()-start)*1000)
    print("Pinned model checksum: OK")
    print("OpenCV:",cv2.__version__,"output shape:",out.shape,"score transform:",mode)
    print(f"CPU DNN median {statistics.median(samples):.2f} ms, P95 {np.percentile(samples,95):.2f} ms")
    print("Synthetic input only; not a face or accuracy test. Excludes full-res crop/alignment and concurrent pipeline.")
if __name__=="__main__":main()
