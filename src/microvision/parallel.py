"""Bounded per-crop worker pool and ordered video writer."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import queue
import threading
import time
import numpy as np


class CropWorkers:
    """Share immutable ONNX sessions, isolate RTMLib Python wrapper state.

    The CUDA EP may still serialize kernels; parallel submission is not
    evidence of simultaneous GPU execution. Results remain in input order.
    """
    def __init__(self,workers=1):
        self.workers=workers
        self.pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix="crop") if workers>1 else None

    def map(self,fn,items):
        items=list(items)
        return list(self.pool.map(fn,items)) if self.pool and len(items)>1 else [fn(x) for x in items]

    def infer(self,model,frame,boxes):
        if not boxes:raise ValueError("No crops; do not invoke RTMLib's full-frame fallback")
        if self.pool is None or len(boxes)==1:return model(frame,boxes)
        def one(box):
            # RTMPose.preprocess converts self.mean/std to arrays. A shallow
            # wrapper copy isolates those attributes without loading new weights.
            return copy(model)(frame,[box])
        results=self.map(one,boxes)
        return np.concatenate([p for p,_ in results],axis=0),np.concatenate([s for _,s in results],axis=0)

    def close(self):
        if self.pool:self.pool.shutdown(wait=True)


class OrderedVideoWriter:
    """Dedicated writer, bounded RAM queue, no frame drops or reordering."""
    def __init__(self,writer,depth=4):
        self.writer=writer
        self.queue=queue.Queue(maxsize=depth)
        self.error=None
        self.encode_ms=[]
        self.closed=False
        self.thread=threading.Thread(target=self._run,name="video-encoder",daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            frame=self.queue.get()
            if frame is None:break
            if self.error is not None:continue
            try:
                t=time.perf_counter()
                self.writer.write(frame)
                self.encode_ms.append((time.perf_counter()-t)*1000)
            except Exception as exc:self.error=exc
        try:self.writer.release()
        except Exception as exc:
            if self.error is None:self.error=exc

    def write(self,frame):
        """Transfer ownership of this newly rendered array; never mutate it afterwards."""
        if self.closed:raise RuntimeError("Video writer already closed")
        if self.error is not None:raise RuntimeError("Video encoding failed") from self.error
        self.queue.put(frame)
        if self.error is not None:raise RuntimeError("Video encoding failed") from self.error

    def release(self):
        if not self.closed:
            self.closed=True
            self.queue.put(None)
            self.thread.join()
        if self.error is not None:raise RuntimeError("Video encoding failed") from self.error
