# Validation status — v0.2.0

Local validation:
- Python sources compile.
- Ten tracker/motion/correlation unit tests pass.
- Setup scripts pass Bash syntax checks.
- RTMLib 0.0.16 Body/Wholebody interfaces inspected.
- Synthetic 1280 × 720, 30 FPS, 60-frame MP4 produced; CSV and benchmark JSON verified.
- No model inference, CUDA session, or video of actual students verified in v0.2.0. Earlier real inference was not completed. Platform-specific ONNX Runtime telemetry opt-out is implemented but not independently network-audited.

Synthetic tests are not AI benchmark evidence. First RunPod preflight with synthetic pixels, then authorized classroom-video experiment, remain pending.
