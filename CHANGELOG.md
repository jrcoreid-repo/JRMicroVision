# Changelog

## 0.2.0
- Restored Git ignore rules, data/output placeholders and synthetic CI.
- Added RTMPose body mode and clarified RTMW whole-body backend.
- Rolling group motion-correlation proxy, with missing and constant data handled as N/A.
- Added model preflight, benchmark comparison, source hash, package provenance and provider guard.
- Disabled ONNX Runtime platform-specific telemetry before model sessions; no network isolation guarantee.
- Real classroom accuracy and GPU performance remain unverified.

## 0.1.0
- Initial source repository and RunPod installation procedure.
- RTMO anonymous tracking baseline; optional RTMPose whole-body visibility mode.
- Body normalization and relative motion history.
- Transparent video annotations, CSV and benchmark JSON.
- Synthetic smoke mode and geometric tracker unit tests.
- No emotion classification or micro-expression validity claims.
