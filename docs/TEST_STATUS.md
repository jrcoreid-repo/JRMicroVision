# Validation status — v0.6.0

- 32 local unit tests passed, including torso association with missing leg landmarks, reacquisition after a short synthetic gap, ambiguity abstention for overlapping synthetic poses, locked-slot expiry, HOLD separation/expiry, and face ROI fallback.
- 1280 × 720, 30 source FPS, 60-frame synthetic stable + face-mode video generated and opened. Verified all 240 slot-frame rows: initial 2 confirmation frames, fixed four IDs thereafter, missing observations and visual hold flags kept separate.
- Visually inspected synthetic face HOLD and pose HOLD frames. Actual classroom video/face weights not processed by the author.
- Crowded/classroom identity switches, pose/face availability, face attribution, angle accuracy and actual RunPod latency remain unvalidated. These are synthetic tests, not accuracy evidence or GPU inference benchmarks.
- ONNX Runtime platform-specific telemetry opt-out remains implemented but not independently network-audited. Use authorized footage only; models and dataset terms require review.
