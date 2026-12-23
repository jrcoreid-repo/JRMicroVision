# Changelog

## 0.13.4
- Opt-in parallel independent RTMO sessions and YuNet tile instances, original-order candidate union, independent pose/face tile settings, and bounded asynchronous rendering with ordered video encoding. No intentional frame skipping, model replacement or stale measurements.
- Median and p95 stage wall times in benchmark JSON; per-frame write-submit time in profile.csv. Concurrent stages may overlap. Extra GPU sessions require additional memory; real model/CUDA throughput not measured.
- 94 local unit tests with mock tile engines; 30 decoded synthetic frames with asynchronous rendering and identical raw CSV compared to v0.13.3.

## 0.13.3
- Adjustable heatmap opacity (0–1, default 0.75) and more visible fixed display saturation at 8% moving pixels. Original smooth gradient and EMA retained; raw motion and detector logic unchanged. Both visualization settings recorded in benchmark.json. 92 unit tests and 30 decoded synthetic frames verified; raw CSV byte-identical to v0.13.2.

## 0.13.2
- Default smooth heatmap: bilinear interpolation, Gaussian spatial smoothing and fixed-scale alpha blending; display-only video-time EMA (0.75 s), matching zone cards and timeline. Raw CSV motion values unchanged. Missing observations remain missing. Optional grid style and adjustable smoothing.
- Experimental original + enhanced detection union with duplicate suppression, opt-in via `--classroom-dual-pass`. Independent current face and body-pose observations remain separate. Models unchanged; real recall and FPS unverified.
- 91 unit tests and 30-frame synthetic CPU smoke validated. No real classroom footage/model/CUDA benchmark.

## 0.13.1
- Compact class-level summary, timeline, and fixed mini zone cards with moving-pixel fraction and present face-box count. Stable row-major heatmap zone labels, responsive wrapping, optional hide `--no-classroom-zone-cards`. No individual cards or emotion scoring.
- Add coarse face-box counts to zones.csv; missing detector is blank, observed zero stays zero. No model or flow changes. 86 unit tests and 30 decoded synthetic frames with consistent six face-box observations per frame.

## 0.13.0
- New opt-in whole-class mode: uncapped full-frame and overlapping tile RTMO body + independent YuNet face observations, optional original-pixel Face6 validity counts, detection-only luma contrast/denoise and interpolation. Individual mode preserved.
- DIS baseline and optional torchvision RAFT-Large flow; local temporal-change gate reduces flow propagation into static regions. Coarse fixed-scale movement heatmap, aggregate timeline, anonymous debug drawings, GPU telemetry and aggregate CSV. No persistent IDs, affect, attention or engagement classification.
- 84 local unit tests; synthetic 60-frame video with six pose observations, 720 zone rows and local movement validated. Real model/CUDA/RAFT accuracy and performance not tested. SCRFD and neural restoration deferred.

## 0.12.0
- Compact Inter/Pillow HUD refresh: slim device telemetry, adaptive four-slot dock, cleaner face preview and status, collision-aware ID tags, signed geometry bars and gap-preserving motion plots.
- Alpha-composite only occupied bands and scene tags; keep OpenCV for source geometry and crops. Full metrics remain in exports; no inference/track/measurement changes.
- 74 local unit tests and 60 synthetic video frames decoded. Controlled local renderer-only median 16.8 ms vs 19.5 ms prior; actual RunPod throughput unverified.

## 0.11.0
- Default person-first confidence cascade: strong boxes may start local paths; weak boxes may recover confirmed recent paths only. Vectorized motion/IoU/scale gates, tight gap association, merged-box and near-tie rejection. Legacy tracker available for A/B.
- Locked subject slots stay missing after trajectory retirement; ambiguous visual holds are invalidated. No appearance, facial identity or cross-clip association. New association diagnostics distinguish low-score matches and uncertainty from true observations. Default stable geometric lifetime reduced to 0.8 seconds for cascade.
- 69 local unit tests and two 60-frame CPU synthetic smoke tests passed; one controlled confidence-drop slot improved from 40/49 to 49/49 observed frames. Not a real classroom or CUDA benchmark. Face/pose models unchanged.

## 0.10.0
- Optional facial geometry: lip corner lift, mouth gap, and temporary-reference brow movement. Four bars describe measurements in percent of observed inter-eye distance; no emotion or FACS/AU classification.
- Fresh landmark/angle/scale validation and explicit missing values, with geometric flags and restricted CSV + coverage. Existing pose/face models and parallel processing unchanged.
- 60 local unit tests passed and 60 synthetic video frames decoded; real geometry and GPU performance unvalidated.

## 0.9.0
- Optional 1–4 concurrent per-crop workers for person-first pose and per-slot face stages; each YuNet worker has its own detector, model weights/session shared.
- Optional bounded asynchronous video writing, cached HUD text rasterization, and separate median/p95 stage-wall-time profiling. No intentional frame skips, model changes or slot changes.
- 55 local unit tests passed; synthetic 60-frame video fully decodes and slot observations match v0.8.1. Real CUDA throughput and model-level equivalence pending.

## 0.8.1
- Preserve actual YOLOX detector scores from embedded-NMS or raw model outputs; configurable confidence filter, default 0.40.
- Person-first locks slots after a one-second observation window using median area weighted by square-root confidence and temporal coverage; brief loss at selection can still reserve a slot.
- Selected ID confidence labels, optional gray unselected candidate boxes with confidence/area, and restricted persons.csv diagnostic export.
- 48 local unit tests and synthetic dropout render passed. Real GPU and actual detector output/recall remain unverified.

## 0.8.0
- Optional person-first mode: YOLOX person boxes, motion/IoU association for all boxes, initially largest confirmed subject slots locked, RTMPose only on selected boxes.
- Independent person/pose/face observation status, spatial face search when pose is missing, box corner markers and separate stage times.
- No biometric or appearance re-identification, no emotion inference. RTMO-L pose-first remains available.
- 44 local unit tests and synthetic independent-dropout / baseline rendering passed; real tracking and CUDA performance unverified.

## 0.7.0
- Compact hardware parameter strip and redesigned four subject cards, preserving source-video overlay only.
- Optional facial activity bar (short-window non-rigid landmark displacement in percent of visible face-box width). No emotion categories, emotion intensity, attention or engagement scoring.
- Quality and head-angle gates; no fabrication during missing frames or visual holds. Per-frame measured values and reasons plus benchmark coverage.
- 38 local unit tests and synthetic dropouts + deformation render passed; real-footage metric interpretation, landmark accuracy and CUDA performance pending validation.

## 0.6.0
- Added opt-in stable profile: torso-joint displacement and motion association, three-consecutive-frame confirmation, ambiguous-match abstention, locked slots and finite 1.6 s geometry retention.
- Adaptive display-only smoothing of current pose and face landmarks; at most 0.25 s labeled visual holds by default. No carried-forward measurements, identity recognition or face matching.
- Lower YuNet threshold in stable mode and short spatial hint for fresh face detection when body is detected but head keypoints are absent.
- Export separate hold flags and ambiguous observations; keep actual data gaps.
- 32 local unit tests and synthetic dropout render passed; crowded classroom identity continuity and GPU speed remain unvalidated.

## 0.5.0
- Kept RTMO-L compatible; optional local YuNet + RTMPose-Face6 per-slot geometry.
- Fresh face crops and landmark dots in both the slot cards and scene; approximate yaw/pitch and 2D roll, N/A on missed/weak geometry. No separate face images, identity matching or emotion inference.
- Removed cost from video HUD; optional loop cost remains benchmark JSON only. Added face-stage latency and face coverage outputs.
- Pinned detector setup with SHA-256 verification and blank-pixel model preflight; actual GPU face inference has not been validated by the author.
- 25 local unit tests, synthetic face and dropout render passed.

## 0.4.1
- Stable subject-card slots and slot colors, including when all observations are missing. Explicit WAITING/NO POSE/TRACKING; missing pose values N/A and historical traces have gaps.
- New IDs replace only expired missing slots; optional lock retains first assigned IDs.
- Disable pose-motion calculation across missed frames; resume on consecutive observations.
- Optional geometric retention/grace CLI controls, per-frame slot status CSV and observed-when-assigned coverage.
- Synthetic four-subject dropout test, 21 local unit tests; no real GPU accuracy validation.

## 0.4.0
- Inter typography, glass-style HUD, small colored ID tags, four per-subject movement histories and visible head geometry.
- Removed group-motion/correlation display and CLI calculation; retained legacy metric utilities.
- Local GPU/VRAM/power/thermal telemetry, process RAM/CPU, and optional measured-loop cost estimate.
- Export individual summaries and resource samples.
- Synthetic pipeline and 18 unit tests passed locally; real GPU measurement and overlay speed pending RunPod validation.

## 0.3.0
- Default focus limited to four simultaneously tracked subjects, prioritized by visible pose bounding-box area and confidence. Retain selected IDs through brief occlusions, optionally lock IDs for the whole clip.
- Focus-only rendering, track CSV and group metrics; detected totals retained separately.
- Observable head point and approximate two-dimensional eye-line roll for visible eye landmarks. No yaw/pitch, gaze, emotion classification or identity matching.
- CLI overrides for focus limit, locking and head indicator.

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
