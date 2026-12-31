#!/usr/bin/env python3
"""Local deterministic A/B on synthetic I420 crops. No camera, Hailo, or saved images."""
import argparse
import time
import numpy as np
from mesh import i420_allocate,preprocess_crop,aligned_roi_side,stage_factor


def case(w,h):
    packed,(y,u,v)=i420_allocate(w,h)
    # Gradients and mild detail, deterministic across runs.
    yy=np.arange(h,dtype=np.int32)[:,None]
    xx=np.arange(w,dtype=np.int32)[None,:]
    y[:]=np.clip(32+150*xx/max(1,w-1)+20*np.sin(yy/17)+8*((xx//13+yy//11)%2),16,235).astype(np.uint8)
    u[:]=np.broadcast_to(112+(18*np.sin(xx[:,:w//2]/41)).astype(np.int32),u.shape)
    v[:]=np.broadcast_to(134+(16*np.cos(yy[:h//2,:]/33)).astype(np.int32),v.shape)
    side=aligned_roi_side(max(w,h))
    left=2*((side-w)//4)
    top=2*((side-h)//4)
    # All paths use the same even-aligned ROI and padding for a fair pixel test.
    return packed,(left,top,side-w-left,side-h-top)


def main():
    import cv2
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations",type=int,default=25)
    args=parser.parse_args()
    if not 5<=args.iterations<=200: parser.error("iterations must be 5..200")
    cv2.setNumThreads(1)
    print("Synthetic I420 crop benchmark; all modes use the same aligned ROI.")
    print("Pixel delta is NOT landmark accuracy. Timing is median/p95 in ms.")
    print("source     ROI   k   RGB             YUV             staged          staged vs YUV  MAE vs YUV")
    for w,h in [(96,96),(384,384),(960,960),(1440,1440),(960,1440),(1920,1920),
                (1474,1474),(2302,2302),(3000,3000),(1920,3000)]:
        crop=case(w,h)
        side=w+crop[1][0]+crop[1][2]
        k=stage_factor(side)
        modes=("rgb","yuv","staged")
        samples={mode:[] for mode in modes}
        result={}
        for i in range(args.iterations+3):
            # Rotate the order to reduce warmup/order and thermal bias.
            for mode in modes[i%3:]+modes[:i%3]:
                begin=time.perf_counter()
                result[mode]=preprocess_crop(cv2,crop,mode)
                elapsed=(time.perf_counter()-begin)*1000
                if i>=3: samples[mode].append(elapsed)
        median={m:float(np.median(samples[m])) for m in modes}
        p95={m:float(np.percentile(samples[m],95)) for m in modes}
        mae=np.abs(result["yuv"].astype(np.int16)-result["staged"].astype(np.int16)).mean()
        print(f"{w:4}x{h:<4} {side:4} {k:3} "+
              " ".join(f"{median[m]:7.2f}/{p95[m]:<7.2f}" for m in modes)+
              f" {median['yuv']/max(median['staged'],1e-9):7.2f}x {mae:12.3f}")



if __name__=="__main__": main()
