# Validation status — v0.7.0

- 38 local unit tests passed, including rigid similarity invariance, non-rigid synthetic change, invalid landmarks, head-turn rejection, gap reset and slot replacement.
- 60-frame 1280 × 720 / 30 source FPS synthetic video rendered with stable face mode and facial activity. All 240 slot-frame rows verified; facial values are absent when face observations are missing or held. Visually checked compact top strip, individual cards and activity bars.
- Synthetic face shapes are arbitrary test geometry, not actual facial movements or emotion labels. No actual student footage or model weights were processed by the author.
- Real-footage geometric measurement, detector/track reliability and CUDA speed require RunPod validation. No emotion, attention, engagement, or micro-expression accuracy claim.
- Use authorized footage and review model/data terms. ORT telemetry opt-out remains implemented, not independently network-audited.
