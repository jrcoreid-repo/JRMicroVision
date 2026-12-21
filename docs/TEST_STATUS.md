# Validation status — v0.4.0

Local validation:
- Python sources compile; 18 unit tests pass.
- Synthetic 1280 × 720, 30 FPS, 60-frame MP4 produced; individual summaries, telemetry and benchmark outputs verified.
- Inter typography and layout visually checked with synthetic subjects.
- Local CPU/RSS samples populated; GPU unavailable in local smoke environment, correctly N/A.
- User-reported v0.2.0 RunPod RTMO-M inference achieved 93.82 FPS offline on a 1280×720, 30 FPS, 363-frame clip. This is not a measurement of v0.4 or of live camera latency.
- v0.4 actual GPU telemetry, overlay throughput and real-footage pose/track quality remain unverified by the author.

Synthetic tests are not AI benchmark evidence. ONNX Runtime platform-specific telemetry opt-out remains implemented, not independently network-audited. Run authorized RunPod video experiments separately.
