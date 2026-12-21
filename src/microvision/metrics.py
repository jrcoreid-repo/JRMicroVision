"""Geometry-only temporal group indicators; not emotion or attention scores."""
from collections import deque
from itertools import combinations
import math
import numpy as np

class MotionCorrelation:
    """Median Pearson correlation of aligned relative-motion trajectories.

    A positive coefficient means measured motion magnitudes tend to rise/fall
    together in this window; it does not establish synchronized gestures.
    Missing observations are never imputed as zero.
    """
    def __init__(self, fps: float, seconds: float = 3.0, min_seconds: float = .75, compute_stride: int = 1):
        self.window=max(2,round(fps*seconds))
        self.min_samples=max(3,round(fps*min_seconds))
        self.series: dict[int, deque] = {}
        self.stride=max(1,compute_stride)
        self.last_computed=-self.stride
        self.last_ids=()
        self.cached=(None,0)

    def update(self, frame: int, tracks) -> tuple[float | None, int]:
        earliest=frame-self.window+1
        for t in tracks:
            if t.motion is not None and math.isfinite(t.motion):
                self.series.setdefault(t.id,deque()).append((frame,float(t.motion)))
        for id_,samples in list(self.series.items()):
            while samples and samples[0][0]<earliest:
                samples.popleft()
            if not samples:
                del self.series[id_]
        active_ids=[t.id for t in tracks if t.id in self.series]
        ids=tuple(sorted(active_ids))
        if ids==self.last_ids and frame-self.last_computed<self.stride:
            return self.cached
        self.last_ids=ids
        self.last_computed=frame
        aligned={id_:dict(self.series[id_]) for id_ in active_ids}
        correlations=[]
        for a,b in combinations(active_ids,2):
            shared=sorted(aligned[a].keys()&aligned[b].keys())
            if len(shared)<self.min_samples:
                continue
            x=np.array([aligned[a][f] for f in shared])
            y=np.array([aligned[b][f] for f in shared])
            if np.std(x)<1e-6 or np.std(y)<1e-6:
                continue
            corr=float(np.corrcoef(x,y)[0,1])
            if math.isfinite(corr):
                correlations.append(float(np.clip(corr,-1,1)))
        self.cached=(float(np.median(correlations)),len(correlations)) if correlations else (None,0)
        return self.cached
