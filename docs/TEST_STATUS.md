# Validation status — v0.5.0

- 25 local unit tests passed, including head-ROI clipping, face-candidate association, duplicate rejection, synthetic PnP neutral orientation and earlier tracker/focus tests.
- Four-subject face-mode smoke render: 1280 × 720 at 30 source FPS, 60 frames, individual and full-body dropouts plus separate face dropout. Verified persistent cards and face crop/landmark layout with synthetic observations.
- Local test uses synthetic geometry and detector/model doubles, NOT actual face model inference. No real footage or model weights processed during validation by the author.
- Actual CUDA Face6 output/session, YuNet model loading, face attribution, head angle accuracy, throughput and performance remain pending target RunPod preflight and authorized video experiment.
- Prior user reported RTMO-L subject tracking more stable than other tested modes. This is anecdotal and not an accuracy benchmark.
- ORT platform-specific telemetry opt-out remains implemented, not independently network-audited. Use synthetic tests first; verify model and dataset permissions before real footage.

Synthetic timing is **not** GPU inference or real-camera latency.
