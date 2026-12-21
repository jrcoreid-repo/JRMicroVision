"""RTMO, RTMPose and RTMW whole-body via RTMLib/ONNX Runtime."""
import numpy as np
from .tracker import make_detection

class PoseBackend:
    def __init__(self, device, model, quality, threshold):
        import onnxruntime as ort
        # Disable ONNX Runtime platform-specific telemetry before creating sessions.
        if not hasattr(ort, "disable_telemetry_events"):
            raise RuntimeError("ONNX Runtime telemetry opt-out API unavailable; verify this runtime before using research data.")
        ort.disable_telemetry_events()
        if device=="cuda" and hasattr(ort,"preload_dlls"):
            try:
                ort.preload_dlls(directory="")
            except Exception as exc:
                print(f"CUDA preload note: {exc}")
        if device=="cuda" and "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("CUDAExecutionProvider missing. Run scripts/setup_runpod.sh; use --device cpu only for debugging.")
        from rtmlib import Body, Wholebody
        common=dict(mode=quality, to_openpose=False, backend="onnxruntime", device=device)
        if model=="rtmo":
            self.engine=Body(pose="rtmo", **common)
        elif model=="rtmpose":
            self.engine=Body(**common)
        elif model=="wholebody":
            self.engine=Wholebody(**common)
        else:
            raise ValueError(f"Unsupported model: {model}")
        self.threshold=threshold
        self.providers=[]
        # RTMLib session attributes may vary by release. Report observed ones,
        # and reject an observed CPU-only fallback in a requested GPU model.
        for child in (getattr(self.engine,"pose_model",None),getattr(self.engine,"det_model",None)):
            if child is None:
                continue
            for obj in vars(child).values():
                fn=getattr(obj,"get_providers",None)
                if callable(fn):
                    ps=fn()
                    self.providers.append(ps)
                    if device=="cuda" and "CUDAExecutionProvider" not in ps:
                        raise RuntimeError(f"Model session fell back to CPU: {ps}")
        if device=="cuda" and not self.providers:
            raise RuntimeError("CUDA session could not be verified; do not benchmark an unknown provider.")
        print("ORT available providers:",ort.get_available_providers())
        print("Model session providers:",self.providers or "not introspectable; check ORT messages and nvidia-smi")

    def infer(self, frame):
        points,scores=self.engine(frame)
        if points is None or scores is None or np.asarray(points).size == 0:
            return []
        points=np.asarray(points)
        scores=np.asarray(scores)
        if points.ndim==2:
            points=points[None,...]
            scores=scores[None,...]
        result=[]
        for p,s in zip(points,scores):
            d=make_detection(p,s,self.threshold)
            if d is not None:
                result.append(d)
        return result
