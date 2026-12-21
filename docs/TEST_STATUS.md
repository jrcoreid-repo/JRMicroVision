# Validation status — v0.9.0

- 55 local unit tests passed, including six previous person-first tests: box bounds, motion association with reorder/dropouts/expiry, abstaining on ambiguous matches, area-based confirmation and lock, independent face search after pose loss, and selected-only pose calls.
- Four new tests passed: embedded-NMS confidence retention, raw YOLOX score and NMS decoding, late-arriving foreground beating early background, and confidence ranking with a brief gap at lock. These are fabricated outputs, not a model integration test.
- Seven new tests passed: parallel crop order/wrapper isolation, empty crop gate, ordered async writer, writer error propagation, cached text pixel equivalence, subject/pose association, and face candidate deduplication.
- Parallel + async synthetic render decoded all 60 frames with identical slot observations to v0.8.1. Local synthetic HUD median 33.0 ms before glyph caching, 15.8 ms after; this is CPU/synthetic-only and not proof of actual GPU throughput.
- 60-frame synthetic person-first render and baseline pose-first render passed. The six synthetic persons produced up to four selected boxes and four fixed slots after the 30-frame initial observation window. Person-box dropout, pose-only dropout and face dropout were distinct, with 26 slot-frame face observations despite missing pose; all four IDs remained assigned after confirmation. These are synthetic scenarios, not model predictions.
- No actual student footage, real face imagery, or real model weights were processed by the author. Real detector recall, attribution, stability, accuracy and CUDA performance require validation on the user's authorized RunPod test.
- Person/pose/face coverage measures availability rather than correctness. No biometric re-identification, emotion, attention, engagement or micro-expression accuracy claim.
- Use authorized footage and review model/data terms. ORT telemetry opt-out remains implemented, not independently network-audited.
