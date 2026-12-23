# JR-CORE MicroVision
### Classroom activity observation · GPU proof of concept

**Version:** 0.13.4 • **Status:** Research prototype; experimental person-first tracking, visible pose/face geometry; actual accuracy and GPU performance pending validation.

MicroVision analyzes a local classroom activity video and produces one annotated MP4 with anonymous short-lived person tracks, skeletal pose and a compact transparent analytics HUD. No dashboard or cloud AI service is needed; this first prototype is designed to run on a GPU Pod. It observes visible motion, not internal emotional state or student performance.

## Implemented in v0.13.4

- Optional person-first pipeline: track detector boxes for the full frame, lock up to four initially largest confirmed boxes, then estimate pose and face only for selected visible boxes.
- RTMO one-stage multi-person body pose estimation, via RTMLib and ONNX Runtime.
- Geometric short-term tracking and anonymous per-clip IDs (not face recognition).
- 17-keypoint COCO-style body skeleton and confidence-filtered landmarks.
- Selectable RTMO one-stage, RTMPose two-stage body, and RTMW whole-body pipelines via RTMLib. Whole-body provides 133 keypoints; the prototype draws the 17 body points and optional visible facial points only.
- Individual relative pose-motion history, head geometry and per-track summary; no group scoring or emotional inference.
- Input SHA-256 and package-version provenance in benchmarks, plus comparison and preflight scripts.
- Focus mode: at most four anonymous tracks at once, retaining selected IDs through a grace period. Focused tracks drive overlays and motion metrics.
- Observable 2D head position and eye-line roll when the landmarks are visible; no emotion, gaze or 3D head pose inference.
- Optional pose-linked face mode: YuNet face detection in selected head regions, RTMPose-Face6 106 landmarks, fresh per-slot face crops, approximate orientation. No face recognition or emotion classification.
- Optional facial activity bar: measured short-window landmark deformation, not an emotion, engagement or attention classifier. Compact hardware strip and redesigned individual cards.
- Optional stable mode: torso-joint and motion association, conservative ambiguity rejection, three-frame confirmation, locked slots, bounded and explicitly labeled visual HOLD. No facial ReID.
- Fixed display slots remain in place even when all poses disappear; missing observations are N/A with gaps in individual histories, never interpolated.
- Transparent Inter-font HUD with color-linked ID chips, individual time-series cards and a compact local hardware telemetry strip.
- GPU load, VRAM, power and temperature via NVML; process RSS and CPU core-equivalents via psutil; estimated measured-loop USD cost when an hourly rate is supplied.
- Track/frame, per-subject summary and resource telemetry CSV files, plus detailed benchmark JSON.
- Original source video FPS; audio omitted. Per-subject cards show relative pose motion/s and optional visible facial-landmark count.
- 30–60 second test limit, CPU smoke and tracker tests.

## Classroom mode — full-scene observation (v0.13)

The existing `--mode individual` remains the default and is unchanged. Choose `--mode classroom` for an uncapped scene: independent RTMO-L body-pose estimation, full-frame + overlapping tiled YuNet face detection, optional Face6 landmark validity counts on **original pixels**, and dense optical flow. No subject IDs, per-person history, face identity, emotion, attention or student-performance inference. Counts are detector observations, not unique attendance or ground-truth coverage; occlusion, duplicate boxes and detector errors remain possible.

The whole-class HUD includes a smoothly interpolated spatial heatmap, class-level pose/face counts, valid landmark-set count, moving-pixel fraction, history, stage times and GPU/VRAM/RAM. Optional anonymous skeletons/face boxes can reveal failures for visual debugging (`--classroom-debug-detections`); do not publish identifiable source footage. Use only permission-cleared clips in private local storage.

```bash
cd /workspace/JRMicroVision
git pull --ff-only
source .venv/bin/activate
python scripts/setup_face.py
python main.py --mode classroom --input data/classroom.mp4 \
  --quality performance --classroom-tiles 2 \
  --classroom-enhance denoise --classroom-upscale 2 \
  --classroom-landmarks --classroom-flow dis \
  --classroom-grid 4 3 --classroom-debug-detections \
  --parallel-workers 4 --async-write --max-seconds 30 \
  --output outputs/classroom_v013
```

**Compact zone strip (v0.13.1):** default 4×3 grid has 12 miniature cards in one landscape row, independent of the number of detected people. Each card shows moving-pixel percentage and current face-box count (F); these counts are not coverage ratios or emotion values. Matching Z01…Z12 labels appear on the heatmap. Zones CSV now includes `face_box_observations` (blank if the detector is disabled). Cards wrap for larger grids/narrow frames and are hidden automatically when they would obscure too much of the scene. Add `--no-classroom-zone-cards` for a minimal class overview. No change to inference, flow, or individual mode. 86 unit tests and 30-frame synthetic smoke verified zone totals.

**Smooth heatmap (v0.13.2):** the default `--classroom-heatmap-style smooth` removes cell borders and uses bilinear interpolation and Gaussian spatial smoothing over the coarse zone data. Colors keep the same fixed scale; zero is transparent and unavailable values are not filled with stale data. A video-time exponential moving average (default `--classroom-heatmap-smooth-seconds .75`) stabilizes the motion heatmap, zone percentages and matching class motion timeline. Increasing the time constant makes the view steadier but slower to respond. Use `0` to disable temporal smoothing, or `--classroom-heatmap-style grid` to restore the coarse cell visualization. The CSV measurements are always raw; interpolation is visualization, not added measurement resolution. Face and pose overlays/counts reflect current detections, not invented replacements when one detector misses.

**Higher-contrast heatmap (v0.13.3):** maximum overlay opacity defaults to 0.75 and the fixed color scale saturates at 8% moving pixels, making subtle movement more visible on CCTV. Use `--classroom-heatmap-opacity 0.65 --classroom-heatmap-max 10` for a more moderate look, or `--classroom-heatmap-opacity 0.4 --classroom-heatmap-max 20` for the prior settings. Opacity is the maximum alpha; lower motion remains more transparent. A lower saturation ceiling increases visibility but clips color distinctions above that ceiling. Both settings affect display only and are recorded in benchmark.json; they do not alter motion detection or the raw CSV. Keep the same scale when comparing clips.

**Dual-view detection (optional):** with `--classroom-dual-pass --classroom-enhance denoise`, run each independent detector on both the original and enhanced frame, merge results, and suppress spatial duplicates. This is an unvalidated recall experiment, not guaranteed accuracy improvement; inference work can approximately double and false positives can increase. Test on a short permission-cleared clip and compare current face/pose observations, duplicates and throughput. A face-only observation is valid even if no body pose is available, and a body-only observation is valid even if the face is obscured.

**Accuracy experiments:** `--classroom-tiles 1` (full frame only), `2` (full frame + 4 overlapping regions), or `3` (full frame + 9). Duplicate pose suppression uses spatial overlap and common keypoint proximity; face NMS uses IoU. `--classroom-enhance none|contrast|denoise` compares original inputs, CLAHE, or luma bilateral denoising + CLAHE. Detection-only preprocessing does not change the displayed footage or original-pixel motion/landmark inputs. Upscale is ordinary interpolation and cannot recreate lost detail. Neural video restoration and SCRFD are not yet integrated; current independent detector is YuNet. Optional normalized ROI `--classroom-roi .02 .07 .80 .98` is an **example** for cropping a static overlay/wall, not a calibrated ROI for every camera. Set it to fit your scene. `--no-face` disables face scans. `--classroom-landmarks` counts sets with >=60 valid points in faces >=48 source pixels; it does not measure emotion or validated geometric accuracy.

**Throughput experiment (v0.13.4):** `--classroom-pose-workers 2 --classroom-face-workers 3 --classroom-async-render --opencv-threads 1 --async-write` uses one independently initialized RTMO session per pose worker, one YuNet instance per face worker, and a bounded render stage overlapping the next frame's inference. Tile results are restored to original order before global duplicate suppression; every frame is still analyzed and encoded in order. Default worker counts are 1 and asynchronous rendering is opt-in. More pose sessions consume extra VRAM and concurrent submission does not guarantee CUDA kernel overlap or increased FPS. If memory or throughput worsens, reduce pose workers to 1; test face workers and OpenCV threads together to avoid CPU oversubscription. No new models or automatic frame skipping. `--classroom-pose-tiles 1 --classroom-face-tiles 2` optionally reduces RTMO to a full-frame scan while retaining tiled face detection, at possible cost to small/occluded pose recall. Benchmark JSON records median/p95 stage wall times, actual region and worker settings, and render mode. Stage times overlap, so do not sum them to infer FPS. Synthetic tests check ordering and raw CSV equality, not real inference accuracy or GPU throughput.

**GPU motion option:** DIS is the dependency-free baseline. If compatible CUDA PyTorch and torchvision already exist *inside the active venv*, verify using `python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"` and repeat with `--classroom-flow raft --classroom-flow-size 960` and a fresh output directory. RAFT-Large loads official torchvision weights on first use, preflights on blank pixels, and computes flow on original images; requires additional runtime and VRAM. If CUDA resources are inadequate, reduce flow size or use `--no-classroom-parallel`. Parallel submission is not proof of simultaneous GPU execution. Actual model inference and RAFT CUDA are not verified locally.

Motion measures the fraction of ROI pixels with local luma change and flow magnitude above `--classroom-motion-threshold` (default 0.30% image diagonal per second). Overall translational flow is removed heuristically; only a fixed camera is assumed. Perspective, compression, moving objects, illumination and blur confound motion. It is not a physical speed, student activity score, or engagement index. The heatmap is image-space, not a reconstructed classroom map; fixed display saturation defaults to 8% moving pixels (`--classroom-heatmap-max`), raw values remain 0–100%. First frame flow is unavailable (blank CSV, N/A); it is not a zero-motion observation.

Outputs: `annotated.mp4` (or MP4V fallback), `classroom.csv` (aggregate frame counts and moving-pixel fraction), `zones.csv` (coarse zone statistics), `profile.csv`, `telemetry.csv`, `benchmark.json`. Model warm-up and final conversion are excluded from processing FPS. No per-person or identity logs. Model accuracies and actual classroom/GPU throughput require real validation. Local validation for v0.13.2: 91 unit tests and a 30-frame synthetic CPU run (no real models), with display smoothing, gradient continuity, missing values and raw zone export checked. Do not treat synthetic counts as detection accuracy.

## Repository upload

Create a GitHub repository (public source code is fine, no subject data) named `JRMicroVision`. Extract this ZIP, then upload the **contents inside** the JRMicroVision folder to the repository root. Alternatively use Git locally:

```bash
cd JRMicroVision
git init
git add .
git commit -m "Initialize JRMicroVision PoC"
git branch -M main
git remote add origin https://github.com/jrcoreid-repo/JRMicroVision.git
git push -u origin main
```

If the remote already has a README or other commits, clone the existing repository first and copy these project files into the clone instead of overwriting history. Check `git status` before pushing. Do not commit classroom videos, results containing individuals, credentials, or weights. The `.gitignore` provides a first layer, not a substitute for reviewing staged files.

## RunPod quick start

1. Create an NVIDIA GPU Pod with a CUDA 12 / cuDNN 9 compatible environment and Python 3.10+. Use a GPU with adequate VRAM; select an affordable hourly offer.
2. Open a terminal (SSH or Jupyter terminal). Clone this repo using your own authorized access, or upload the extracted source folder.
3. Upload an authorized 30–60 s clip to private Pod storage at `data/classroom.mp4`. Do not commit it to GitHub.
4. Execute:

```bash
cd JRMicroVision
bash scripts/setup_runpod.sh
source .venv/bin/activate
python scripts/preflight.py --model rtmo --quality balanced
python main.py --input data/classroom.mp4 --max-seconds 30 --output outputs/trial_001
```

Models download from upstream on first use; preflight runs on a blank synthetic frame, never classroom data. ONNX Runtime platform telemetry is explicitly disabled before session creation; this does not guarantee all dependencies or the cloud platform are network-isolated. Keep footage off the Pod until the environment and data transfer permissions are reviewed. This can take time and requires Internet connectivity. Review upstream model provenance and usage rights before downloading/deploying. Inspect console output (model CUDA providers) and monitor GPU usage with `nvidia-smi`. A provider listing alone is not full proof of GPU utilization.

### Focus mode (default: four subjects)

By default the largest visible pose boxes with confidence weighting fill four slots. The four HUD slots retain their IDs through a 1.2 s absence; after that an available new visible ID may replace the missing ID in the same slot. With no replacement, the missing ID stays labeled NO POSE. Unfilled slots show WAITING; all missing values are N/A. The color belongs to the slot; the ID label changes on replacement. To keep the first four selected IDs fixed through the clip, add `--lock-subjects`. Use `--max-subjects 0` to restore all-track mode with four stable display slots. Optionally experiment with `--max-missing-seconds 1.2 --focus-grace-seconds 1.5` for longer geometric retention. Longer retention can increase false associations; it is not person recognition. This limits analysis/overlay, not the model's total detection compute. The head marker estimates an observed image-plane center; HEAD ROLL is approximate eye-line roll in degrees (blank if eyes are not visible or too small).

```bash
python main.py --input data/classroom.mp4 --max-subjects 4 --quality balanced --output outputs/focus_001
python main.py --input data/classroom.mp4 --max-subjects 4 --lock-subjects --output outputs/focus_locked
```

### Upgrade an existing RunPod environment to v0.8

```bash
cd /workspace/JRMicroVision
git pull --ff-only
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py --input data/classroom.mp4 --model rtmo --quality performance --max-subjects 4 --output outputs/trial_rtmo_l_v05
```

Set the hourly rate to your actual Pod price in USD/hour, or omit it. The optional benchmark JSON loop-cost estimate excludes setup, warm-up, final transcoding, idle time and other billing charges. Local device resource samples are captured approximately twice per wall-clock second (not video second); unavailable metrics display N/A. All-track mode can show more skeletons but the HUD shows at most four individual cards.

### Person-first tracking (v0.8 experimental)

```bash
cd /workspace/JRMicroVision
git pull --ff-only
source .venv/bin/activate
python main.py --input data/classroom.mp4 --pipeline person-first \
  --model rtmpose --quality performance --max-subjects 4 --stable \
  --face --face-quality performance --facial-activity \
  --output outputs/trial_person_first
```

This uses existing RTMLib 0.0.16 models: YOLOX-X full-frame person detection, independent short-term box/motion association for all detected people, then RTMPose-X on the selected person boxes only. RTMPose runs its own top-down crop/affine transform and returns coordinates in the source frame. Since v0.8.1, retain the genuine detector confidence from the pinned YOLOX output: score is the exported NMS confidence, or objectness times person probability for a raw YOLOX head. By default, collect one second of box observations before assigning four slots. Rank by median of box area × square root of confidence, mildly weighted by observation coverage (0.7 + 0.3 × observed fraction). Require at least three observations in stable mode and recent visibility; a short dropout just at selection does not disqualify the subject. After assignment, a larger newcomer does not displace a locked slot. The default threshold is 0.40; embedded model NMS/thresholds can still suppress detections before this filter. These scores are detector scores, not calibrated probabilities of identity or distance. Unobserved person boxes remain missing; in v0.11 person-first cascade stable mode, geometric reassociation expires after 0.8 s by default (legacy stable mode: 1.6 s). Set `--no-lock-subjects` to allow replacement after the grace period. No biometric or appearance re-identification is used.

A current person box keeps its ID visible even if pose estimation fails; face search may use an upper-body ROI if pose head landmarks are unavailable. Face association remains spatial and may be ambiguous or incorrect with overlapping people. Body and face observations can drop independently. The HUD displays person-box corner markers, `BOX LIVE` / `BOX LOST`, pose N/A, and separate detector / selected-pose / face timings. Held observations are not measurements. `slots.csv` adds `person_status`; `tracks.csv` adds separate person and pose status; `frames.csv` adds detector and selected-pose times/counts. Benchmark coverage is reported separately for person, pose and face.

For diagnosis, add `--show-person-candidates --person-conf 0.40 --focus-init-seconds 1.5`. Unselected detections appear in gray with track ID (or unmatched), confidence and image-area percentage; selected IDs show confidence on their tag. `persons.csv` records post-detector boxes, confidence, area, association and selection, not ground truth. If a foreground person has a gray box, investigate ranking/association; if there is no box, investigate detector recall, occlusion or upstream NMS. Lowering the confidence threshold may help raw detections but can admit false positives and cannot recover boxes already suppressed by embedded NMS. The initial observation window delays pose/face processing; it is not a change to the source frame rate.

This mode is not guaranteed to prevent ID switches or increase FPS. It adds a full-frame detection stage but only runs pose for up to four selected people; test the same authorized clip against the unchanged RTMO-L pose-first baseline. First use may download YOLOX-X / RTMPose-X models; there are no new pip dependencies. Actual detector recall, attribution, tracking continuity and CUDA performance are unvalidated. Use permission-cleared footage, not a public repository or public output share.

### Compact HUD (v0.12)

The output remains a single annotated MP4 with no web dashboard. The renderer combines OpenCV for source-frame geometry and crops with Pillow/Inter typography and alpha-composited panels. The new layout has a smaller telemetry strip, stable compact subject cards, collision-aware scene chips, explicit tracking status, face preview with landmark overlay, motion history with real gaps, and signed geometric bars. On narrow portrait video the cards use two columns. On small inputs secondary telemetry entries are omitted to avoid collisions; full telemetry remains in the CSV and benchmark. Face geometry flags remain in CSV, while the overlay emphasizes values and missing/quality status. Only occupied HUD regions are alpha-blended to reduce full-frame conversion overhead.

No model, association, measurement, inference, CSV, or output-frame-rate changes. Run the same v0.11 command; no dependency changes needed. Local validation: 74 unit tests and a 60-frame synthetic smoke run. A local controlled renderer-only microbenchmark showed median 16.8 ms vs 19.5 ms for the previous renderer (1280x720, synthetic 4-slot frames, one OpenCV thread); actual RTX/real-video throughput remains unverified.

### Tracking stability (v0.11)

Person-first now defaults to `--person-tracker cascade`, a custom conservative confidence-cascade association (not an upstream ByteTrack/OC-SORT implementation). It tracks all accepted detector candidates, with up to four fixed analysis slots. High confidence (default 0.40) may seed a trajectory; lower confidence (default 0.15) may only update a recent confirmed trajectory with strong spatial agreement. The focus ranking uses strong observations only. If the detector export has already suppressed weak boxes, recovery cannot restore them.

Motion prediction is capped at 0.25 s, geometric gates tighten after missing observations, and close competing or merged boxes are rejected. Short ambiguous gaps can recover only with a unique match. Persistent ambiguity (~0.35 s) retires the path; the locked slot remains missing instead of silently following someone else. Cached visual holds are invalidated during ambiguous association. Motion-only tracking cannot guarantee continuity when paths cross or a person disappears; no appearance or face recognition, no cross-video matching, and no predicted poses or faces enter measurements.

Run an A/B experiment using the same permission-cleared local clip, configuration and output length:

```bash
git pull --ff-only
source .venv/bin/activate
python main.py --input data/classroom.mp4 --pipeline person-first --person-tracker cascade \
  --person-conf 0.40 --person-low-conf 0.15 --focus-init-seconds 1.5 \
  --max-subjects 4 --stable --lock-subjects --quality performance \
  --face --face-quality performance --facial-activity --facial-geometry \
  --parallel-workers 4 --async-write --max-seconds 30 \
  --output outputs/trial_tracking_v011
```

Repeat with `--person-tracker legacy` and a fresh output path to compare the v0.10 association. For an association-only test, omit face and facial-geometry/activity flags in both runs. Add `--show-person-candidates` for visual debugging (can increase overlay cost). Only set `--no-lock-subjects` if you explicitly want new track IDs to replace long-absent slots; the new ID is a different trajectory, not recognition of the previous person.

Review `persons.csv` for high/weak matches, rejected candidates and ambiguity; `slots.csv` for observed/weak_match/missing/ambiguous; `benchmark.json` for event diagnostics and per-slot coverage; and `profile.csv` for timing. These are diagnostics, not measured ID-switch counts, which require annotated ground truth. Compare the same clips with visually inspected trajectory annotations and quantify missing observations as well as ID switches.

Local synthetic validation: 69 unit tests and two 60-frame CPU smoke runs (cascade and legacy). In a deliberately introduced 9-frame confidence dip, one locked slot had 49/49 person observations in cascade versus 40/49 in legacy; both retained four locked slots. This is a controlled synthetic geometry test, **not** evidence of real classroom accuracy or RTX throughput. Face model, landmark model, analysis and visual design are unchanged.

### Visible facial geometry (v0.10 experimental)

Add `--facial-geometry` to face mode. It reuses the existing Face6 LaPa-format 106 landmarks without another inference model. The HUD adds four geometric measurements expressed as percent of the observed inter-eye-center distance:

- Lip lift: signed height of the inner lip center relative to both outer corners (positive when both corners are above the center).
- Mouth gap: visible inner lip separation.
- Brow up Δ: signed change in central brow-to-eye height relative to a temporary first valid reference.
- Brows in Δ: signed decrease in the inner-brow spacing relative to that reference.

The brow reference is the median of the first 0.5 seconds of consecutive valid observations; it is not assumed neutral. It resets on face/region loss, ID replacement or a large change in head orientation. Bars indicate positive geometry direction only; negative values are shown numerically. The bar display ranges are 15, 35, 12 and 12% of observed inter-eye distance respectively; raw values are not clipped. Non-exclusive descriptive flags are based on simple illustrative geometry thresholds (not trained probabilities, emotion categories, FACS/AU coding, personality, attention or performance). No flag means no threshold crossed, not a neutral emotional state. Geometry uses fresh observations only; missing facial evidence remains blank/N/A even during visual HOLD. Small faces, substantial head turns, invalid angles and missing landmarks are rejected.

```bash
python main.py --input data/classroom_v3.mp4 --pipeline person-first \
  --quality performance --max-subjects 4 --person-conf 0.40 \
  --focus-init-seconds 1.5 --stable --face --face-quality performance \
  --facial-activity --facial-geometry --parallel-workers 4 --async-write \
  --output outputs/trial_v3_geometry
```

Restricted `facial_geometry.csv` records geometric observations, missing reasons and descriptive flags per selected slot/frame; no raw landmark arrays or affect inference. Source mapping: [MMPose LaPa-to-COCO landmark correspondence](https://github.com/open-mmlab/mmpose/blob/main/configs/wholebody_2d_keypoint/rtmpose/cocktail14/rtmw-l_8xb320-270e_cocktail14-384x288.py), [Face6 model zoo](https://mmpose.readthedocs.io/en/dev-1.x/model_zoo/face_2d_keypoint.html). Actual model landmark ordering, geometry accuracy and GPU throughput must be confirmed using appropriately authorized staged footage before use in research. These are geometric proxies, not a validated FACS detector.

### Parallel crop workers and performance profiling (v0.9)

For a first controlled GPU comparison on the same authorized clip:

```bash
python main.py --input data/classroom.mp4 --pipeline person-first \
  --quality performance --max-subjects 4 --person-conf 0.40 \
  --focus-init-seconds 1.5 --stable --face --face-quality performance \
  --facial-activity --parallel-workers 4 --async-write \
  --output outputs/trial_v090_parallel
```

`--parallel-workers 4` concurrently submits up to four independent selected body or face crop tasks through a bounded thread pool. Python-side crop wrapper state is isolated; existing ONNX sessions and model weights are shared. Each CPU YuNet worker uses its own detector instance. Person detection, frame-to-frame tracking, candidate deduplication, facial geometry and slot updates remain ordered. GPU kernels may still serialize in the provider; this is not GPU-core pinning, true tensor batching, or a claimed CUDA speedup. Blank-pixel preflight exercises parallel crops; if the GPU/runtime fails, use `--parallel-workers 1`. OpenCV internal threads default to 1 with concurrent workers to reduce oversubscription; adjust `--opencv-threads 2` experimentally.

`--async-write` uses a dedicated CPU encoding thread with a bounded four-frame queue and backpressure. It never drops or reorders frames; total processing throughput includes draining the queue. The source FPS and requested models are unchanged. Cached font masks reduce CPU HUD overhead while preserving layout. To compare, repeat the exact same settings with `--parallel-workers 1 --no-async-write` and a different output directory; for isolating worker effects set the same `--opencv-threads 1` on both.

`profile.csv` and benchmark JSON `stage_profile` report median/p95 per-stage wall times: person detector, selected pose, tracking, face detector, face landmarks, analysis, overlay, writer submission/encoding and decoding. Parent stages include their substages and must not be summed together. Async encoding overlaps the loop. Actual RTX 5090 speed and output equivalence on real models are pending GPU validation; no new dependencies.

### Experimental face/head geometry on RTMO-L

The primary body model remains RTMO-L (performance mode). Face mode is opt-in, applies to up to four displayed slots, and uses local processing only. Before using authorized footage, review the upstream model/data terms and your research permissions, including cloud processing and face-crop output. Prepare and preflight using synthetic blank pixels:

```bash
python scripts/setup_face.py --preflight --device cuda --quality performance
python main.py --input data/classroom.mp4 --model rtmo --quality performance --face --face-quality performance --max-subjects 4 --output outputs/trial_face_001
```

YuNet (pinned 2023mar weights) detects a face inside a pose-derived head ROI. The detector is CPU, and RTMPose-Face6-M runs on the requested CUDA device (256×256 input; 106 LaPa-format landmarks). The first run downloads the face model from OpenMMLab; preflight verifies its output shape and CUDA provider using blank pixels. No new pip dependency for an existing working installation. Face mode uses conservative spatial gates and rejects tiny face boxes (default source width/height at least 28 px) and ambiguous or overlapping duplicate associations. A missing face yields N/A, while the body skeleton/pose-motion graph can remain active. In the pose-first baseline, a missing body pose also removes the face observation: it is a pose-linked head observation, not an independent face tracker. In person-first mode, face search can use a current person box even when pose is missing. Identity continuity is not guaranteed, and no face embeddings are computed.

Yaw and pitch are experimental generic-template PnP estimates from detector landmark geometry, using assumed intrinsics and rejection for poor reprojection or inadequate face landmarks. Roll is a 2D eye-line angle. Values are N/A when invalid; none is a calibrated head-angle, gaze, emotion, or attention measurement. Face previews are composited in the same video and not written as separate files. They increase identifiability: use only appropriately authorized footage, do not upload raw or annotated video publicly. Retain or share output only under the approved research protocol. Face detector and landmark estimators add compute; benchmark body inference separately from total face-stage wall time and processing FPS.

For an entirely synthetic render without any model download:
```bash
python main.py --input data/synthetic_smoke.mp4 --smoke-dropouts --face --max-seconds 2 --output outputs/smoke_face
```

### Dynamic classroom: opt-in stable tracking

For the RTMO-L + Face6 baseline, use:

```bash
python main.py --input data/classroom_v2.mp4 --model rtmo --quality performance --face --face-quality performance --stable --max-subjects 4 --output outputs/trial_stable_001
```

The default (without --stable) remains the earlier geometric tracker. Stable mode uses corresponding torso joints when available, short motion prediction and conservative ambiguity rejection; ambiguous observations intentionally remain missing instead of forcing a match. The first four sufficiently confirmed tracks (three consecutive observations) occupy fixed locked slots. Missing track retention is 1.6 seconds, with a 2.0-second slot grace for unlocked mode. If an ID truly expires, a locked slot stays unavailable, rather than quietly changing students; restart or explicitly use `--no-lock-subjects` to permit replacement. This is finite, within-clip geometric tracking, not biometric recognition or a guarantee against identity switches.

The display smooths small coordinate jitter; it can show the last observed skeleton (muted, HOLD) and an in-memory last face thumbnail (HOLD with age) for **at most 0.25 seconds** by default. A dashed LAST FACE box is not a fresh face detection. These do not modify pose-motion, head angles, current measurements, or original observation CSV values. Missing observations/graphs still use N/A/gaps. Longer occlusion cannot be solved by holding a box. Disable visual carry-over with `--visual-hold-seconds 0`. The option is capped at 0.5 seconds. Face detector confidence threshold is 0.70 in stable mode (versus 0.75 baseline); a short previous geometric ROI can guide fresh face detection if the current body is observed but head points are unavailable. Face geometry never establishes or recovers identity. For very small faces, experiment with `--min-face-px 24`, understanding that lower quality source pixels increase false/unstable results.

Use the same authorized clip and manual track annotations to compare. `slots.csv` has explicit hold flags; `benchmark.json` counts display hold frames and ambiguous detection observations separately. Hold frames are not successful detections. A locked but missing slot is an honest gap, not a tracking success.

```bash
python main.py --input data/synthetic_smoke.mp4 --smoke-dropouts --face --stable --max-seconds 2 --output outputs/smoke_stable
```

### Visible facial activity (optional)

```bash
python main.py --input data/classroom.mp4 --model rtmo --quality performance --face --face-quality performance --stable --facial-activity --max-subjects 4 --output outputs/trial_activity_001
```

The bottom cards now show **FACIAL ACTIVITY**, a descriptive measurement of visible non-rigid landmark change—not a probability of an emotion or a measure of a student's emotional level, engagement or attention. The measure uses the 80th percentile residual separation of corresponding 106-point facial landmarks, after fitting a robust 2D similarity transform to remove translation, image-plane rotation and uniform scale, as percent of current face-box width. Compares approximately 0.20 seconds of contiguous observations (at 30 FPS, six frame intervals); a median of up to three consecutive valid results minimizes jitter. A 0–5% width display bar saturates at 5%; the numerical value and CSV retain the actual measurement. The scale is a visualization convention, not a validated emotion or clinical threshold.

This experimental geometry requires face dimensions at least 36 pixels, at least 60 common visible landmarks, usable approximate head angles, and limited yaw/pitch change. Missing frames, small faces and large head motion produce N/A and reason codes rather than an invented zero. The system uses only new observations, never a HOLD crop or pose, and clears short histories on gaps and slot changes. Landmark model error, motion blur, viewpoint, speech and ordinary gestures can still affect the measure. It does not identify discrete expressions or internal feelings and must not be used for individual student judgments or grading. The 30 FPS source is not a validated micro-expression instrument. Use research-authorized footage and interpret visible geometry with manual annotation.

No new models or packages required beyond the v0.5 face pipeline. `slots.csv` and `tracks.csv` export `facial_change_pct_width` and `facial_change_status`. The benchmark reports only coverage per slot and the measurement definition, not class emotional rankings. A fresh synthetic check with no model downloads:

```bash
python main.py --input data/synthetic_smoke.mp4 --smoke-dropouts --face --stable --facial-activity --max-seconds 2 --output outputs/smoke_activity
```

### Quality comparison

Pinned RTMLib 0.0.16 presets: RTMO balanced = RTMO-M; RTMO performance = RTMO-L (640×640 full frame); RTMPose performance = YOLOX-X person detector + RTMPose-X (384×288 individual crops). Wholebody performance = YOLOX-M + RTMW 133-keypoint model (384×288). Test the same authorized clip with each configuration:

```bash
python main.py --input data/classroom.mp4 --model rtmo --quality performance --max-subjects 4 --hourly-cost 1.40 --output outputs/trial_rtmo_l
python main.py --input data/classroom.mp4 --model rtmpose --quality performance --max-subjects 4 --hourly-cost 1.40 --output outputs/trial_rtmpose_x
```

Compare coverage and throughput alongside manual annotation of missed poses and ID switches. The observed slot fraction is an availability metric, not accuracy, and different models can prioritize different IDs. Top-down compute can increase with all detected people, not just four HUD slots. No model can guarantee fully occluded landmarks.


```bash
python main.py --input data/classroom.mp4 --quality lightweight --max-seconds 30 --output outputs/trial_light
python main.py --input data/classroom.mp4 --quality performance --max-seconds 30 --output outputs/trial_quality
python main.py --input data/classroom.mp4 --config configs/rtmpose.json --max-seconds 30 --output outputs/trial_rtmpose
python main.py --input data/classroom.mp4 --config configs/wholebody.json --max-seconds 30 --output outputs/trial_wholebody
python scripts/compare_benchmarks.py outputs/trial_001 outputs/trial_rtmpose outputs/trial_wholebody
```

Balanced RTMO is the default to test many people. Two-stage and whole-body are optional experiments that may be slower; facial landmark visibility must be manually checked before claims. Results will vary with distance, overlap, lighting and hardware. Do **not** assume real-time performance until benchmarked. Output directory names must be new.

### Download outputs

- `annotated.mp4`: H.264 video if FFmpeg/libx264 is available; otherwise `annotated_mp4v.mp4`.
- `tracks.csv`: anonymous track key, timestamp, visible keypoint count, motion estimate.
- `frames.csv`: per-frame inference duration, processing speed and tracking counts.
- `subjects.csv`: individual anonymous-track summaries.
- `telemetry.csv`: local hardware and process resource samples.
- `slots.csv`: every frame and display slot, anonymous track ID and status (observed, missing, unassigned). Benchmark includes per-slot observed fraction when assigned.
- `benchmark.json`: throughput, real-time factor, inference p50/p95, config and source resolution/FPS.

Keep all outputs private. Do not share student footage or track-level records outside the authorized scope. Stop the GPU Pod after each experiment and check any ongoing volume charges. See [RunPod workflow](docs/RUNPOD.md).

## CPU smoke test (no model download)

```bash
# On a Python environment with base dependencies installed:
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/make_smoke_video.py
python main.py --input data/synthetic_smoke.mp4 --smoke --max-seconds 3 --output outputs/smoke_001
python main.py --input data/synthetic_smoke.mp4 --smoke-dropouts --max-seconds 2 --output outputs/smoke_dropout
```

Synthetic tracks are explicitly watermarked; never use smoke-test speed as an AI benchmark.

## Architecture

```mermaid
flowchart LR
    A[Local classroom video] --> B[RTMO / RTMPose]
    B --> C[Confidence filtering]
    C --> D[Geometric tracker]
    D --> E[Temporal pose-motion analysis]
    E --> F[Individual Inter HUD]
    F --> G[Annotated MP4]
    E --> H[CSV and performance JSON]
    I[Local resource sampler] --> F
    I --> H
```

## Scientific scope / limitations

IDs are assigned geometrically and reset for each invocation. Occlusion and crossing can cause ID switches and missed tracks. Relative motion is the clipped mean displacement of visible, torso-centered, scale-normalized body landmarks per second, not a calibrated physical velocity; it is sensitive to projection, detector jitter and visibility. Each temporal card uses the same instantaneous plot scale for comparable relative pose-motion traces; missing observations leave gaps. Historical group correlation utilities are retained for earlier experiments, but the v0.4 pipeline no longer calculates or displays group scores. No claim is made that motion, pose, gaze, or expression reveals emotions, learning outcomes, mental health, or attention. Real micro-expression studies need appropriate close-up imaging, temporal sampling, and validated annotation. This 30 FPS baseline is not a validated micro-expression detector.

For research involving children, obtain appropriate permissions, apply data minimization and restrict retention/access. No face identification, persistent person identifiers or decisions about students are included. See [Data handling](docs/DATA_HANDLING.md) and [Benchmark protocol](docs/BENCHMARK.md).

## Roadmap

- v0.1: baseline (this repo).
- v0.2: model comparison, group motion correlation and experimental facial-landmark visibility (this repo). Geometric head orientation remains future work.
- v0.3: focus selector and observable 2D head geometry (this repo); action labels with dataset validation remain pending.
- v0.4: refined per-individual HUD and local hardware resource/cost profiling (this repo).
- v0.4.1: persistent slot layout, explicit missing poses and per-slot coverage (this repo).
- v0.5: optional pose-linked facial landmark and head-orientation prototype (this repo).
- v0.6: opt-in temporal stability profile, bounded visual carry-over, and explicit dropout reporting (this repo).
- v0.7: compact video HUD and optional descriptive facial landmark deformation signal.
- v0.8: optional person-box-first tracking and selected-body crops; real footage validation pending.
- v1.0: demonstration release after empirical validation.

See [upstream dependencies](docs/DEPENDENCIES.md). No upstream weights are bundled; project license and release terms are to be decided by JR-CORE.
