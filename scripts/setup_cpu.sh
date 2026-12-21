#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt 'onnxruntime>=1.21,<2'
python -m pip install --no-deps rtmlib==0.0.16
python -c "import cv2; import onnxruntime as ort; ort.disable_telemetry_events(); from rtmlib import Body, Wholebody; print('CPU imports OK')"
echo "Activate using: source .venv/bin/activate"
