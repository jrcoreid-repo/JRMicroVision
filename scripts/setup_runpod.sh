#!/usr/bin/env bash
# CUDA 12 / cuDNN 9-compatible GPU Pod, Python 3.10+.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v nvidia-smi >/dev/null || { echo "GPU not visible: choose an NVIDIA GPU Pod."; exit 1; }
nvidia-smi
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt 'onnxruntime-gpu[cuda,cudnn]>=1.21,<2'
# Avoid installing CPU ORT or duplicate GUI OpenCV wheels requested by RTMLib.
python -m pip install --no-deps rtmlib==0.0.16
python - <<'PY'
import cv2, numpy, scipy, onnxruntime as ort
ort.disable_telemetry_events()
if hasattr(ort, 'preload_dlls'):
    ort.preload_dlls(directory="")
print("ONNX providers:", ort.get_available_providers())
assert "CUDAExecutionProvider" in ort.get_available_providers(), "GPU provider missing"
from rtmlib import Body, Wholebody
print("Imports OK. Actual CUDA session is checked on first inference.")
PY
echo "Activate using: source .venv/bin/activate"
