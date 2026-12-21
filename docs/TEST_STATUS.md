# Validation status — v0.8.0

- 44 local unit tests passed, including six new person-first tests: box bounds, motion association with reorder/dropouts/expiry, abstaining on ambiguous matches, area-based confirmation and lock, independent face search after pose loss, and selected-only pose calls.
- 60-frame synthetic person-first render and baseline pose-first render passed. The six synthetic persons produced up to four selected boxes and four fixed slots. Person-box dropout, pose-only dropout and face dropout were distinct, with 34 slot-frame face observations despite missing pose; all four IDs remained assigned after confirmation. These are synthetic scenarios, not model predictions.
- No actual student footage, real face imagery, or real model weights were processed by the author. Real detector recall, attribution, stability, accuracy and CUDA performance require validation on the user's authorized RunPod test.
- Person/pose/face coverage measures availability rather than correctness. No biometric re-identification, emotion, attention, engagement or micro-expression accuracy claim.
- Use authorized footage and review model/data terms. ORT telemetry opt-out remains implemented, not independently network-audited.
