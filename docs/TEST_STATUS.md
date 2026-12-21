# Validation status — v0.3.0

Local validation:
- Python sources compile.
- Sixteen tracker/motion/correlation/focus/head unit tests pass.
- Setup scripts pass Bash syntax checks.
- RTMLib 0.0.16 Body/Wholebody interfaces inspected.
- Synthetic 1280 × 720, 30 FPS, 60-frame MP4 produced; CSV and benchmark JSON verified.
- No real GPU test run by the changes author in v0.3.0. User-reported v0.2.0 RunPod RTMO-M inference achieved 93.82 FPS offline on a 1280x720, 30 FPS, 363-frame clip; v0.3.0 focused tracking and head geometry remain unverified on real footage. Earlier real inference was not completed. Platform-specific ONNX Runtime telemetry opt-out is implemented but not independently network-audited.

Synthetic tests are not AI benchmark evidence. First RunPod preflight with synthetic pixels, then authorized classroom-video experiment, remain pending.
