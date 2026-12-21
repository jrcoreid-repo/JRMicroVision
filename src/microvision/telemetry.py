"""Local performance sampling only: no remote telemetry service or accounts."""
from collections import defaultdict
import os
import threading
import time

FIELDS=("wall_seconds","gpu_name","gpu_util_pct","vram_used_mib","vram_total_mib","gpu_power_w","gpu_temp_c","process_rss_mib","process_cpu_cores")

class ResourceSampler:
    def __init__(self, interval=.5, gpu=True):
        self.interval=interval
        self.gpu=gpu
        self._stop=threading.Event()
        self._lock=threading.Lock()
        self._latest={}
        self.samples=[]
        self._nvml=None
        self._handle=None
        self._process=None
        self._thread=None
        try:
            import psutil
            self._process=psutil.Process()
            self._process.cpu_percent(None)
        except (ImportError, OSError):
            pass
        if gpu:
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nvml=pynvml
                first=os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0].strip()
                if first.startswith("GPU-"):
                    self._handle=pynvml.nvmlDeviceGetHandleByUUID(first)
                else:
                    # Single-GPU Pod default; when a numeric index is specified, use it.
                    self._handle=pynvml.nvmlDeviceGetHandleByIndex(int(first) if first.isdigit() else 0)
            except Exception:
                self._handle=None

    def _read(self):
        s={key:None for key in FIELDS}
        s["wall_seconds"]=round(time.perf_counter()-self.start_time,4)
        def safe(key,fn):
            try:s[key]=fn()
            except Exception:pass
        if self._process:
            safe("process_rss_mib",lambda:self._process.memory_info().rss/(1024**2))
            safe("process_cpu_cores",lambda:self._process.cpu_percent(None)/100.)
        v,h=self._nvml,self._handle
        if v is not None and h is not None:
            def name():
                n=v.nvmlDeviceGetName(h)
                return n.decode() if isinstance(n,bytes) else str(n)
            safe("gpu_name",name)
            safe("gpu_util_pct",lambda:v.nvmlDeviceGetUtilizationRates(h).gpu)
            try:
                m=v.nvmlDeviceGetMemoryInfo(h)
                s["vram_used_mib"]=m.used/(1024**2)
                s["vram_total_mib"]=m.total/(1024**2)
            except Exception:pass
            safe("gpu_power_w",lambda:v.nvmlDeviceGetPowerUsage(h)/1000.)
            safe("gpu_temp_c",lambda:v.nvmlDeviceGetTemperature(h,v.NVML_TEMPERATURE_GPU))
        with self._lock:
            self._latest=s
            self.samples.append(s)

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._read()

    def start(self):
        self.start_time=time.perf_counter()
        self._read()
        self._thread=threading.Thread(target=self._loop,daemon=True,name="local-resource-sampler")
        self._thread.start()
        return self

    def latest(self):
        with self._lock:return dict(self._latest)

    def close(self):
        self._stop.set()
        if self._thread:self._thread.join()
        self._read()
        if self._nvml:
            try:self._nvml.nvmlShutdown()
            except Exception:pass

    def summary(self):
        values=defaultdict(list)
        for s in self.samples:
            for k,v in s.items():
                if isinstance(v,(int,float)) and k!="wall_seconds":values[k].append(v)
        return {"sample_count":len(self.samples),"interval_s":self.interval,
            "gpu_name":next((s["gpu_name"] for s in self.samples if s["gpu_name"]),None),
            "peak_vram_mib":max(values["vram_used_mib"],default=None),
            "peak_rss_mib":max(values["process_rss_mib"],default=None),
            "mean_gpu_util_pct":sum(values["gpu_util_pct"])/len(values["gpu_util_pct"]) if values["gpu_util_pct"] else None,
            "mean_gpu_power_w":sum(values["gpu_power_w"])/len(values["gpu_power_w"]) if values["gpu_power_w"] else None,
            "peak_process_cpu_cores":max(values["process_cpu_cores"],default=None),
            "scope":"GPU board/device-wide NVML snapshots; process RSS and CPU core-equivalents from psutil. Missing sensors are null. Sampling is local and approximate."}
