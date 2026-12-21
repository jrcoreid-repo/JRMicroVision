# Benchmark & experiment protocol

Use the same authorized clip for all model comparisons. Record source resolution, source frame rate, duration, camera motion, visibility and lighting. Report exact model family/quality, package versions, GPU and driver, VRAM, and CUDA provider. Preserve config and command.

## Facial geometry (v0.10)

Optional geometric measurements use observed inter-eye distance as a scale, plus a temporary initial brow reference; values are not calibrated FACS action units or probabilities. Validate landmark topology, camera pose, size, measurement repeatability and reference behavior against annotated staged images/video. Report missingness and accuracy independently; never interpret descriptive flags as internal affect, engagement, or classroom performance. JSON availability counts do not imply correctness. No new model is required.

## Parallel comparison (v0.9)

Use the same clip, models, focus initialization, confidence, face flags, worker thread setting and machine. Compare worker counts 1/2/4 and async writer on/off, with different output directories; `--opencv-threads 1` isolates the effect of worker count. Record `stage_profile` and processing FPS, GPU telemetry and VRAM, not just GPU utilization. GPU kernels may serialize even with concurrent crop submission. `profile.csv` records per-frame stage wall times; `body_backend_ms` includes person detection and selected pose, `face_stage_ms` includes face detection and landmark work. Do not sum nested stages, and async encode happens concurrently. All completed frames are encoded in order, and final queue drain is included in measured wall time; final H.264 transcoding remains excluded. No inference frames skipped. Validate real model geometry and attribution before claiming equivalence.

## Person-first comparison (v0.8)

Compare `--pipeline person-first --model rtmpose --quality performance --face --stable` against `--pipeline pose-first --model rtmo --quality performance --face --stable` on the same authorized clip. Match the same four subjects manually. Record independently: person-box coverage, pose coverage, face coverage conditional on a current person box, observed ID switches and fragmentation. Person-first v0.8.1 ranks the initial one-second window by median detector area times square-root genuine confidence, weighted by observed fraction; locks selected slots. Larger entrants are not automatically chosen. `persons.csv` reports the individual post-detector confidence, areas, assignment and ranking score. Inspect gray candidate boxes with `--show-person-candidates` to distinguish detection failure from selection/association failure. Neither area nor confidence measures distance or identity correctness. `person_detection_ms_median` and `selected_pose_stage_ms_median` measure separate backend stages; combined inference excludes association. A present person box does not imply a valid pose or face. Compare identity attribution and landmark correctness manually, not just availability.

## Performance metrics

- Processing throughput = processed frames / measured wall seconds, including read, inference, tracking, display drawing, CSV and intermediate MP4 writing.
- Real-time factor = processing throughput / source FPS; ≥1 is the throughput target for offline evaluation, not validation of live acquisition latency.
- Inference median and p95 measure elapsed backend call time; not pure kernel timing.
- Warm-up first inference and final MP4 transcode excluded. The annotation FPS label uses a reciprocal of the trailing mean of the previous frame intervals. A displayed 0 precedes a valid sample.
- Focus selection is a visual prioritization by estimated visible body box area and confidence; at most four active subjects by default. `max_simultaneous_tracks` is now focused concurrency and `max_detected_tracks` is all detected/tracked concurrency. `unique_focused_ids` is the total selected ID count in the clip, not a person count.
- Head roll is an approximate image-plane eye-line angle; if eyes are occluded or separation is under 8 px, it is unavailable. It is not calibrated 3D head rotation or attention.
- Unique IDs assigned are tracker sessions, **not unique students**. Max tracks is concurrent detected track count, not verified attendance.
- Verify temporal ID continuity manually on occlusions/crossings. For a labeled sequence, record ID switches, fragmentation, misses, false positives and keypoint quality. Do not report precision/recall without labeled data.
- Sparse or missing motion data remain blank/NA, not zero. Relative pose motion is a geometric proxy; calibration and robustness studies are pending.
- Optional whole-body mode reports visible face landmark count as a technical visibility indicator only.
- v0.4 exports each subject’s geometric motion history and summary rather than group correlation. v0.4.1 retains fixed slots during missing observations and omits motion across gaps. `slots.csv` logs observed, missing or unassigned for every slot/frame. Observed fraction when assigned = observed frames / assigned frames; empty slots are not included in the denominator. This measures availability, not correctness or identity continuity. Different models may choose different tracks, so validate on manually aligned subjects. Longer geometric retention can lead to false associations.
- Local resource sampler collects approximate NVML device-wide GPU utilization, framebuffer memory, temperature and board power every 0.5 wall-clock seconds; samples may miss short peaks. Process RSS is not total Pod RAM, and process CPU is expressed as utilized core-equivalents (may exceed one). Unavailable sensors are null/N/A.
- Stable mode logs `body_visual_hold` and `face_visual_hold` per slot. Hold uses only last display data, never counts as a current observation. `ambiguous_detection_observations` counts rejected ambiguous detection observations across frames (not unique frames). Track continuity/switch/fragmentation accuracy needs manually aligned ground truth; a locked slot remaining blank is not tracking success.
- Optional facial activity: percent face-box width of p80 residual landmark separation following robust 2D similarity alignment across about 0.20 seconds of contiguous valid observations, then median of up to three valid consecutive results. The display bar is saturated at 5% width purely for visualization; raw displayed number and CSV are not capped. It is not an emotion score or learning/attention/engagement measure; viewpoint, speech, facial motion, and detector error are confounds. Face size at least 36 px, 60 common landmarks, valid head orientation and limited head turn required; missing data stay missing. Benchmark coverage is not accuracy.
- Face mode adds face-stage wall time (ROI detection, association, landmark inference and head geometry). It is not pure GPU kernel time. Face coverage conditional on pose is face detections on pose-observed frames divided by pose-observed frames for each slot; person-first additionally reports face coverage conditional on a current person box; it is availability, not landmark accuracy or identity accuracy. Validate spatial assignment, landmark visibility, head orientation against annotated/calibrated reference, and total latency on the target hardware.
- Cost estimate (JSON only, not video) = measured processing-loop wall seconds × supplied USD/hour / 3600. Not the total RunPod bill: excludes warm-up, setup, final transcoding, idle and separate storage or provider charges.
- Each benchmark stores source SHA-256 and package versions locally for reproducibility; do not publicly release these records without reviewing research-data restrictions.

Example table (fill after real runs):

| Run | GPU | Mode | Source FPS | Processing FPS | RT factor | Inference p95 ms | ID switches |
|---|---|---|---:|---:|---:|---:|---:|
| exp01 | TBD | RTMO balanced | TBD | TBD | TBD | TBD | TBD |

Acceptance for PoC: video opens; skeletons and anonymous IDs visible; conditional missing values correct; FPS measured honestly; no unapproved data sharing; inspect quality across selected visible people.
