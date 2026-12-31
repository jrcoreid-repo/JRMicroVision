#!/usr/bin/env python3
"""Local deterministic A/B on synthetic I420 crops. No camera, Hailo, or saved images."""
import argparse
import time
import numpy as np
from mesh import i420_allocate,preprocess_crop


def case(w,h):
    packed,(y,u,v)=i420_allocate(w,h)
    # Gradients and mild detail, deterministic across runs.
    yy=np.arange(h,dtype=np.int32)[:,None]
    xx=np.arange(w,dtype=np.int32)[None,:]
    y[:]=np.clip(32+150*xx/max(1,w-1)+20*np.sin(yy/17)+8*((xx//13+yy//11)%2),16,235).astype(np.uint8)
    u[:]=np.broadcast_to(112+(18*np.sin(xx[:,:w//2]/41)).astype(np.int32),u.shape)
    v[:]=np.broadcast_to(134+(16*np.cos(yy[:h//2,:]/33)).astype(np.int32),v.shape)
    side=max(w,h)
    left=(side-w)//2
    top=(side-h)//2
    # Positive even input sizes chosen to make symmetric even padding.
    return packed,(left,top,side-w-left,side-h-top)


def main():
    import cv2
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations",type=int,default=25)
    args=parser.parse_args()
    if not 5<=args.iterations<=200: parser.error("iterations must be 5..200")
    cv2.setNumThreads(1)
    print("Synthetic I420 crop benchmark; pixel delta is NOT landmark accuracy.")
    print("source      RGB median/p95 ms   YUV median/p95 ms   speedup   pixel MAE")
    for w,h in [(96,96),(384,384),(960,960),(1920,1920),(960,1440)]:
        crop=case(w,h)
        samples={mode:[] for mode in ("rgb","yuv")}
        result={}
        for i in range(args.iterations+3):
            # Alternate order to reduce warmup/order bias.
            modes=("rgb","yuv") if i%2==0 else ("yuv","rgb")
            for mode in modes:
                start=time.perf_counter()
                result[mode]=preprocess_crop(cv2,crop,mode)
                elapsed=(time.perf_counter()-start)*1000
                if i>=3: samples[mode].append(elapsed)
        a,b=[np.median(samples[m]) for m in ("rgb","yuv")]
        ap,bp=[np.percentile(samples[m],95) for m in ("rgb","yuv")]
        mae=np.abs(result["rgb"].astype(np.int16)-result["yuv"].astype(np.int16)).mean()
        print(f"{w:4}x{h:<4}   {a:7.2f}/{ap:<7.2f}      {b:7.2f}/{bp:<7.2f}     {a/max(b,1e-9):6.2f}x   {mae:7.3f}")


if __name__=="__main__": main()
