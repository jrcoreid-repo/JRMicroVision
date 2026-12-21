# RunPod experiment procedure

- Start with a 30-second clip and balanced RTMO; compare lightweight and performance on exactly the same clip.
- Estimate GPU spend as hourly rate × elapsed hours. Include model downloads, setup, idle time, storage and network-dependent charges. RunPod pricing varies; check the displayed price before launching.
- Choose a CUDA 12 / cuDNN 9-compatible Linux NVIDIA GPU Pod. ONNX Runtime GPU installs CUDA/cuDNN runtime wheels via the setup script. GPU driver must support the selected runtime; if the session rejects GPU verify provider warnings, driver and template. Do not claim a GPU benchmark if sessions fall back to CPU.
- Use private approved storage; no GitHub videos. If using a private repository, clone with authorized access or upload ZIP. Never place a token in a committed file or log.
- On a terminal:
  1. `bash scripts/setup_runpod.sh`
  2. `source .venv/bin/activate`
  3. `nvidia-smi`
  4. Before uploading classroom data, run `python scripts/preflight.py --model rtmo --quality balanced` on synthetic pixels to check session creation and the upstream download.
  5. `python main.py --input data/classroom.mp4 --max-seconds 30 --output outputs/exp01`
  6. Review rendered MP4. Record GPU model, VRAM usage, observed provider, driver, package versions, and errors.
  7. Save `python -m pip freeze` privately in the experiment record (the intentionally headless/no-deps RTMLib setup may produce dependency-metadata warnings; actual imports and inference must pass).
- FFmpeg is optional; if present and libx264 is enabled it produces an H.264 compatibility copy.
- Download only approved output artifacts. Stop/delete the Pod as appropriate; remove unneeded volumes and files under approved retention rules. Verify charges and do not delete uniquely retained research files without authorization.

## Troubleshooting

- Missing CUDA provider: GPU wheel and GPU driver/template incompatible, or CPU ORT installed. Recreate a clean venv and rerun setup.
- CUDA provider exists but runtime error: verify actual session provider, CUDA/cuDNN libraries, and `nvidia-smi`. If needed use an approved compatible GPU template; do not silently report CPU performance as GPU.
- Model download unavailable: obtain weights from approved upstream source outside the Pod; configure a suitable approved local-model backend in a future revision. First-run cache normally avoids download on later runs.
- No pose results: inspect video resolution/occlusions, compare `performance` mode, validate on a local authorized sample, inspect thresholds in configs.
- Slow output: compare quality modes; benchmark RTMO before optional whole-body. Keep input resolution unchanged for initial test.

### Model comparison

Compare RTMO balanced, RTMPose balanced, and RTMW whole-body on the same clip and duration. Use the identical source resolution, FPS, thresholds where appropriate, and the same GPU. Compare existing results with scripts/compare_benchmarks.py. Preflight each model independently before loading real footage.
