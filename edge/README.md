# jrcore-edgeAI v0.6.5 — JR-CORE MicroVision

## Device autostart (setup branch; OLED hardware optional)

The installed native Windows application remains compatible. On the Pi,
finish the recording and stop any manually launched engine with Ctrl+C
before starting the systemd-managed engine (never own the camera twice).
The existing NetworkManager profile must assign eth0 the static
10.77.0.2/24 address; WLAN remains independent. Using the existing operator
user preserves the saved camera calibration and access to installed models.

```bash
cd ~/JRMicroVision-edge
git fetch origin
git switch edge-device-setup
git pull --ff-only
cd edge
sudo bash install_edge_service.sh
sudo systemctl start jrcore-edgeai
sudo systemctl status jrcore-edgeai --no-pager
sudo journalctl -u jrcore-edgeai -b --grep='MicroVision pairing PIN:' -n 1 -o cat
```

Installation verifies model readability and the unit configuration, installs
the fixed poweroff helper, but neither starts nor enables the engine.
The service waits for the dedicated address, runs under the existing
non-root operator, restarts on failure after 15 seconds, and gives the
parent time to shut down its child processes. With the cable disconnected,
it may retry until NetworkManager assigns the address. Systemd active does
not mean the camera/Hailo are fully ready: check logs and live desktop.
A new PIN is generated each engine invocation. Until the OLED arrives,
retrieve the current PIN with the journal command above.

After a successful connection and test recording, enable boot startup:

```bash
sudo systemctl enable jrcore-edgeai
sudo systemctl is-enabled jrcore-edgeai
# Only when no recording is active; SSH will disconnect:
sudo reboot
```

After reconnecting, inspect service status, current boot log, and PIN.
For normal maintenance, finish recordings before stopping/restarting:

```bash
sudo systemctl stop jrcore-edgeai
sudo systemctl start jrcore-edgeai
sudo journalctl -u jrcore-edgeai -b -n 60 --no-pager
# Disable autostart when necessary:
sudo systemctl disable --now jrcore-edgeai
```

OLED defaults to off. Once the SSD1306 128x64 display is verified and its I2C
dependencies installed, edit /etc/jrcore-edgeai/service.env as root, change
JRCORE_OLED=ssd1306, and restart the unit (not during recording).
The installer preserves an existing service.env and camera profile.
The service installation and physical start/reboot/poweroff still need
acceptance testing on the actual Raspberry Pi; unit and software tests are
not evidence of real camera or Hailo readiness.

## Ethernet traffic (v0.6.5)

Status now includes system.ethernet, computed from eth0 RX/TX byte counter
deltas and monotonic elapsed time in the existing once-per-second status loop.
Rates are bits per second, with TX/RX measured from the device perspective.
The sum includes all traffic on eth0, but excludes wlan0. It is not an exact
on-wire physical-layer utilization measurement. A missing/down link, counter
reset, warmup and mock mode yield an unavailable sample, not a fabricated rate.
The native recorder exports these values to telemetry.csv when available.

## Camera controls (native desktop v0.1.5)

Engine v0.6.4 exposes paired GET /camera/settings and POST /camera/settings
with a complete allowlisted settings object. The capture process queries
Picamera2's actual control ranges and owns all control changes; two bounded
IPC slots carry settings and acknowledgement/sampled metadata. There are
no shell commands, new packages or extra camera owners. Controls are locked
during active recording; pending settings block new leases and poweroff.
FrameDurationLimits, sensor configuration, geometry and AI are unchanged.
Apply changes are temporary. Save as default applies and atomically saves a
small allowlisted JSON calibration under ~/.config/jrcore-edgeai/camera.json
for the engine's OS account. The capture process reloads it at engine startup;
a malformed, incompatible or rejected profile is ignored with a warning.
Restore defaults resets camera controls and removes the saved profile only.
No participant data is stored in this file. Optional --camera-profile changes
the path; mock mode never uses the real default path. Remote requests cannot
specify paths. Source settings and sampled metadata are logged in session and
telemetry; native desktop exports
camera_controls.csv. Mock tests are not real camera validation.
See desktop/README.md for usage.

## Source-only recorder lease (native desktop v0.1.3)

The new desktop sends POST /record/start with archive_preview=false.
Preview JPEGs are still generated and served live, but not published into
that recording lease's history (no duplicate preview archive on the wire).
Legacy clients that omit the option retain the previous behavior. The
descriptor reports archive_preview for the active lease. No new software
dependencies, changes to camera/Hailo, or new installation of the shutdown
helper. See the native desktop README for the latest commands.
The protocol version is edge-v0.6.2.

## Safe Shutdown update (native desktop v0.1.2; still supported)

Use the latest shared branch, engine arguments and one-time helper installer
in [desktop/README.md](../desktop/README.md). The engine runs unprivileged
and never executes a user-supplied shell command. Only a paired operator at
10.77.0.1 can confirm POST /control/shutdown; it requires --safe-shutdown
and --recording-enabled on the dedicated 10.77.0.2 link. The server denies
shutdown during another recording lease and denies new leases once a
shutdown is queued. The fixed root-owned systemd helper waits 15 seconds
and calls normal OS poweroff. No automatic shutdown on disconnect.
The protocol retains the edge-v0.6.x prefix for compatibility.
No camera/Hailo model or data format changes. The service invocation was
mock-tested only; physical Pi shutdown still needs a manual acceptance test.
The following v0.6.0 and earlier notes are historical.

# JR-CORE MicroVision — Edge v0.6.0 (experimental)

## Current release: paired desktop viewer, live drawn archive and independent OLED

The sections below this release note describe historical versions; use the
following commands for v0.6.0. Existing camera, Hailo models and driver stay
unchanged. No participant datasets are written to the Pi microSD.

### Pi

Stop the previous engine first. Use the system Python.

```bash
cd ~/JRMicroVision-edge
git fetch origin
git switch edge-v0.6.0
git pull --ff-only
cd edge
python3 main.py --ai mesh --mesh-overlap --mesh-workers 2 --cv-threads 1 \
  --detector-preprocess yuv --expression-experiment --expression-fps 3 \
  --recording-enabled --record-buffer-mib 128 --archive-fps 10 --oled mock
```

A fresh six-digit PIN (including leading zeroes) appears in the terminal.
Pairing exchanges it for a random bearer token held by the local recorder.
Five incorrect attempts per minute are allowed globally. Disconnect/re-pair
after a Pi restart. HTTP is **not encrypted**: private directly connected
Ethernet only; no port forwarding, no untrusted shared networks.
One recorder lease at a time expires after 20 seconds without renewals.
Archive encoding and event history are idle until the lease starts.
Pi keeps its bounded RAM buffer, discards it on Stop/expiry, and does not
write session data to disk. The archive rate defaults to 10 FPS in recorder
mode; capture/preview/AI still target 15 FPS. This is intentionally sampled
4K, not a complete 15 FPS raw sequence. CSV source skips include intentional
sampling. Compare idle vs recording and try 12/15 archive FPS if needed.
The optional --archive-jpeg-backend yuv needs simplejpeg and is experimental:
check color/range and timing against OpenCV before adopting it.

### Windows development and distribution

For a development test, update the same branch on the laptop and run
`py -3 recorder_service.py` inside edge. Enter the PIN in the UI, not the shell.
The preview is 1280x720 and inference remains on the Pi. Recording settings
are collapsed; consent is required on every Start. Five-minute rotation is
the default. Data are written incrementally to laptop storage.

Build the future standalone app **once** on Windows (developer machine):

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

The script installs build dependencies into a local virtual environment and
creates dist/JRMicroVision.exe. It does not need to be run by teachers.
The bundled EXE uses pywebview/Edge WebView2, a loopback recorder and bundled
Pillow/FFmpeg. Windows WebView2 Runtime must be present. Native Windows build,
signing, installer, distribution licensing (including bundled FFmpeg), and
low-end laptop performance are not yet validated. The build is a portable
EXE prototype, not a signed installer. Closing while recording requests Stop
and prevents closure until finalization finishes. Close again after completion.
By default the archive goes to the user's JRMicroVision_Records directory.

### What is saved

- clean_4k.mkv: unannotated source JPEG archive (not sensor Bayer RAW).
- preview_720p.mkv: unannotated preview archive.
- display/part_NNNN/display_preview.mkv: actual 720p live video canvas and its
  selected overlay layers composited by the viewer on the laptop, with frame
  ID, sensor timestamp and gaps in frames.csv. No face cards/window chrome.
  One JPEG upload in flight; no unbounded queue. Capture is best effort and
  may skip when the window is hidden or the laptop slow; independent display
  part clock and JPEG compression. Optional checkbox (default on).
- CSV/JSONL event streams; optional offline MP4 (default off) and interval
  face photos with separate consent. Visual-category scores are experimental,
  not measures of internal emotion, engagement, or student performance.
  Store consented data securely; configure access/retention before deployment.

### OLED worker

--oled off (default), mock (terminal), ssd1306 or sh1106. Independent
process, one update per second; status, PIN, LAN IP, camera/AI FPS and CPU
temperature, session activity. Assumes a 128x64 I2C display, bus 1, 0x3c.
OLED UI prototype: JR-CORE 1-bit bitmap logo, six-digit segmented PIN,
rotating system and actual eth0 TX/RX rate screens; REC status when the
recording lease is active; separate initializing, stale and engine-stopped
screens. LAN UP describes the Ethernet link, not an authenticated desktop.
The sample sheet can be generated off-device using Pillow:

```bash
python3 preview_oled.py --out oled_ui_preview.png
```

No additional I2C writes when the framebuffer is unchanged. The hardware
worker still runs separately, at one-second intervals. Mock console output
does not require the hardware libraries. The actual OLED has not yet been
hardware-validated.

Hardware driver requires luma.oled and Pillow; do not enable hardware until
the actual display type, wiring, voltage and I2C bus are verified. --oled-bus
and --oled-address are configurable. A display initialization failure should
not stop the inference engine. Mock and real hardware are different tests.

---

## Historical documentation
# JR-CORE MicroVision — Edge v0.3.3

Experimental Raspberry Pi 5 + Hailo-8 pipeline for the RIIM research instrument.
Separate from the GPU/Runpod prototype at the repository root.

## What runs where

```
IMX477 + PiSP / Picamera2 (one camera process)
    | synchronized request: frame ID, sensor timestamp
    +-- 3840x2160 YUV420 ring --> optional JPEG archive -+
    +-- 1280x720 YUV420 slot --> JPEG preview process --+--> bounded HTTP --> laptop
                              --> Hailo process -------+    clean JPEG + metadata
                                  YOLOv8s pose + SCRFD |
                                  Face Landmarks Lite  |    Canvas2D overlay
                              --> motion process ------+    local archive client
```

- Five independent processes with AI off; six with AI on; a supervisor joins and monitors them.
- **Latest-only**, fixed-capacity shared-memory slots (one writer, multiple readers), with short synchronized copies, no queue of full frames, and skip counters. Not zero-copy. The full-resolution stream (if encoded) is unannotated; 720p preview and inference share the same camera request. Network retains at most 24 previews and 24 results, pairing exact frame IDs only. No overlay if there is no recent matching pair.
- The OS schedules processes across the four CPU cores. OpenCV and common numerical thread pools default to one thread per process. This limits oversubscription but does not guarantee equal CPU load; native camera/Hailo/HTTP workers may have their own threads.
- One Hailo VDevice with round-robin model scheduling, not independent competing Hailo instances. Models use 640×640 letterboxed data; class scores, DFL/NMS, keypoints, resize, and serialization are CPU post-processing. SCRFD returns five facial landmarks. Optional mesh mode runs 468-point Face Landmarks Lite per eligible face. Decoder geometry assumes the exact HEF tensor contracts.
- Motion: 32×18 image-space luma-change grid, EMA smoothing, 5 Hz by default. Not optical flow, not a physical speed, not a validated emotion/engagement metric. Exposure changes and camera movement can confound it.
- Browser draws Canvas2D overlays, avoiding an inference GPU requirement on the laptop. Even CPU-only browsers must decode JPEG; 720p is a starting point, not a measured low-end laptop guarantee.
- Supervised fail-stop on a crashed/stalled worker; restart manually after diagnosing. No driver modifications, automatic upgrades, automatic overclocking, or GPIO commands.

## Pi setup

Use the Raspberry Pi OS system Python (apt-installed camera and Hailo bindings do not normally exist in an isolated pip environment). Preserve your existing functional Hailo driver. In particular, do not overwrite a locally patched driver with package upgrades blindly.

```bash
sudo apt install -y git python3-picamera2 python3-opencv python3-numpy python3-pil
python3 -c "import picamera2, cv2, numpy; print('camera dependencies OK')"
python3 -c "import hailo_platform; print('Hailo Python OK')"
```

Stop a previous camera/streaming program before launch (the camera is exclusive).
For the direct wired LAN, set Pi IP to 10.77.0.2 and laptop Ethernet to 10.77.0.1 on /24; Wi-Fi can remain on a separate routed network. The app defaults to binding **only** the Pi Ethernet IP and port 8000. No auth, TLS or internet-facing deployment; use only on an isolated, trusted LAN. Use consented or synthetic footage during research validation. Do not commit participant footage, metadata or identifiers to the repository.

### Phase 1 — camera, stream, telemetry

```bash
cd edge
python3 main.py --host 10.77.0.2 --port 8000
```

Open http://10.77.0.2:8000/ on the laptop. Defaults: 3840×2160 @ 15 requested FPS, 1280×720 preview, JPEG quality 80/75. Sensor mode requests IMX477 4056×2160 10-bit. Tested sensor mode does not support arbitrary 4K FPS. The process uses OpenCV JPEG encoding, **not** the prior native Picamera2 encoder; measure its actual load and color instead of carrying forward the earlier benchmark.

### Phase 2 — Hailo

First confirm the adapter/card power connection is correct for its actual board and loaded driver is stable; PCIe enumeration alone does not prove power margin. Run the prior standalone Hailo benchmarks after the local driver patch, then verify dmesg and throttling before a sustained live test.

```bash
hailortcli run /usr/share/hailo-models/yolov8s_pose_h8.hef
hailortcli run /usr/share/hailo-models/scrfd_2.5g_h8l.hef
vcgencmd get_throttled
sudo dmesg -T | grep -Ei 'find_vma|hailo_vdma_buffer_map|WARNING:|Oops:|undervoltage|AER:'
```

Expected earlier device identity: Hailo-8 26 TOPS, HailoRT 4.23.0, PCIe Gen2 x1. Prior standalone benchmark was 231.45 pose FPS and 118.45 SCRFD FPS, not simultaneous camera throughput. The SCRFD HEF is compiled for Hailo-8L; it may run with a performance warning on Hailo-8 as seen in the benchmark.

Start pose only, then add face, with separate measurements:

```bash
python3 main.py --ai pose --duration 120
# after clean shutdown:
python3 main.py --ai both --duration 120
```

If slow, try `--ai-fps 10`; capture stays at 15. Compare FPS, skipped frames, stage time, thermal status, RAM and per-core utilization. Do not turn every stage into multiple threads simply to raise CPU usage. With real classroom scenes, small/crowded faces may be missed because full-frame 640×640 inference discards detail. A future release should implement overlapping source-resolution tiles and cross-tile duplicate suppression, then evaluate recall against labeled consented data. No identity recognition, persistent person tracking, emotion or micro-expression classification. Mesh mode adds experimental visible facial geometry only.

### Edge v0.3 — triple-model facial geometry (Pi only)

Prerequisite: the user-downloaded Hailo-8 Face Landmarks Lite HEF at
`../models/face_landmarks_lite.hef` relative to this directory.
The filename is resolved relative to the source tree, not the shell working directory.
Do not upgrade HailoRT or replace the patched driver for this experiment.

```bash
hailortcli parse-hef ../models/face_landmarks_lite.hef
hailortcli run ../models/face_landmarks_lite.hef
# Stop any existing camera/benchmark process:
python3 main.py --ai mesh --duration 180
# Optional: isolate AI + preview and do not waste CPU on unused 4K JPEG archive:
python3 main.py --ai mesh --no-archive --duration 180
```

The user measured 362.68 frame-inferences/s in the standalone landmark HEF
benchmark, with 192x192 RGB input, conv22 (1404 values) and conv25 (one
post-sigmoid presence score). This is face-crop inference throughput, not
classroom frame throughput. The code uses the same scheduler and VStreams
binding as v0.2. Three-model live execution is pending hardware validation.

- In mesh mode, the main raw stream uses a four-slot I420 shared-memory ring
  (about 47.5 MiB at 4K, 35.6 MiB more than the old single slot). The preview
  detection ID and sensor timestamp must match the retained 4K frame.
  The AI worker copies only even-aligned Y/U/V crop regions under the slot
  lock, then pads/resizes them to 192x192 RGB outside the lock; it never
  substitutes newer pixels. Both camera streams have the same aspect ratio
  and are assumed to share a source crop; verify registration on real images.
- Default per-frame budget: 8 largest eligible visible faces; minimum
  face short side 48 source pixels, 1.35 square ROI expansion, presence
  threshold 0.5. These are starting heuristics, not validated quality
  thresholds for micro-expression measurement. All other detected faces
  retain SCRFD geometry. Adjust with `--mesh-max-faces 16`
  (range 1-64), `--mesh-min-px 48`, `--mesh-margin 1.35`,
  `--mesh-presence .5`, and `--main-ring 4` (2-8 slots).
  Dashboard shows detected, attempted, accepted and skipped/unavailable
  crop or model-presence counts. Face ordering is not a persistent track ID.
- Landmark output is normalized source XY plus model-relative Z (not metric
  depth or per-landmark confidence). The browser draws visible XY points.
  Geometry ratios are exploratory eyelid/mouth opening in pixel coordinates
  and null for invalid/out-of-frame component points, **not emotional
  labels, blink counts or a validated micro-expression measurement**.
  No temporal smoothing or multi-person association implemented yet.
- AI stage telemetry separates host preprocessing, Hailo VStream call
  wall time (including transfer/scheduler), pose/face decode, mesh crop,
  mesh preprocessing, mesh call total, mesh decode and total. Mesh timings
  are sums over faces in one camera frame. Mean/P95 use up to 120 observations
  per stage (active frames only for mesh stages). The overall worker time
  includes additional profiling, serialization and IPC. CPU aggregate
  uses the latest up to 30 one-second samples.
- Use `--no-archive` to disable the 4K JPEG process and archive endpoint
  when no recording is needed; 4K capture and exact 4K face crops are
  unchanged. Default archive behavior and laptop receiver code are unchanged.
- Open the existing browser URL and enable Dense landmarks. No software
  installation or GPU inference on the laptop is needed.
- For initial evaluation run one face, then three, then a distant scene
  with consented subjects. Compare matched frames, crop-expired counts,
  pose/face/mesh time and throttling. If mesh is slow, reduce
  `--ai-fps 10` or reduce mesh budget. Full classroom detection still
  needs full-resolution tiles and measured recall; a resized full-frame
  detector can miss distant faces before the mesh is even invoked.

### Edge v0.3.1 — YUV-first landmark preprocessing

v0.3 live test (single face, archive disabled): 15 FPS capture, ~11 FPS AI,
last AI worker time 95.13 ms, rolling mean mesh preprocessing 36.77 ms,
CPU 30-sample average 24.6%, temperature 42.5°C. That is a snapshot and
rolling telemetry, not a controlled full-session benchmark.

The new default `--mesh-preprocess yuv` keeps the exact same synchronized
4K ROI and square padding, but resizes Y, U, and V planes at their native
sampling resolutions (192x192 luma, 96x96 chroma) before converting the
192x192 I420 crop to RGB for Hailo. It also copies strided source slices
directly into contiguous crop planes to avoid temporary flatten copies.
No change to detection thresholds, mesh budget, crop geometry, HEFs,
camera frame rate, frame synchronization or browser rendering behavior.
RGB-first `--mesh-preprocess rgb` retains the v0.3 preprocessing algorithm
for comparison, while sharing the new direct-copy crop implementation.

```bash
# Stop the previous camera process before launching either trial.
python3 -m unittest discover -s tests -v
python3 main.py --ai mesh --no-archive --mesh-preprocess yuv --duration 180
# Compare the same scene, distance, lens settings, face count and lighting:
python3 main.py --ai mesh --no-archive --mesh-preprocess rgb --duration 180
# Optional local synthetic A/B microbenchmark, no camera or Hailo:
python3 bench_mesh_preprocess.py
```

Dashboard displays version and preprocessing mode; compare mean/P95 of
mesh_crop, mesh_preprocess, mesh_infer, total, skipped frames, coverage,
presence and visible geometry under identical conditions. Mesh stage timings
are summed per frame across attempted faces. The synthetic benchmark
reports latency and pixel MAE for several ROI sizes; it is not a landmark
accuracy test. Color/chroma filtering and clipping order differ between
the paths, so byte identity and real landmark accuracy are not assumed.
The full-quality legacy RGB path remains available if quality changes.

Development checks: 17 unit tests pass without OpenCV; two real-OpenCV
tests are skipped when cv2 is unavailable and should run on the Pi.
Mock preview/telemetry and disabled-archive behavior tested; actual Pi
latency improvement and sustained 15 FPS are not yet measured.

### Edge v0.3.2 — staged integer AREA resize and detailed ROI telemetry

The user's Pi benchmark on v0.3.1 confirmed YUV-first preprocessing is quicker
than RGB-first for several matched synthetic crops (median 1920x1920: 3.80
vs 13.52 ms), but the clipped 960x1440 case only improved from 12.70 to
10.62 ms. In live inference there was still ~35–42 ms mean mesh
preprocessing on mixed-size scenes. Padding, resize ratio, memory traffic and
native scheduling may all contribute; the benchmark did not isolate them.

The default `--mesh-preprocess staged` uses the following experimental path:

1. For a large ROI with a non-integer direct model resize ratio, expand its
   square by at most 2*k-2 source pixels to align with an integer reduction
   k (nominally floor(side/384), k>=2). Preserve the center to even-pixel
   accuracy, never shrink the ROI, and use the actual expanded square for
   mapping XYZ back to the original 4K frame.
2. Resize each Y/U/V plane by an exact integer factor using INTER_AREA,
   then resize the much smaller planes to the 192/96 target sizes with
   INTER_AREA. When clipping/padding boundaries align with the same factor,
   add padding after the integer reduction rather than allocating a large
   padded image. If an ROI already has an integer direct resize ratio or
   is small, use the previous direct YUV path to avoid unnecessary work.
3. Convert only the final 192x192 I420 image to RGB. No model, camera
   resolution, frame ID matching, sampling rate or mesh point count change.

This is not pixel-identical to single-step AREA; small crop extent changes,
rounding, and two-stage resampling can affect landmark quality. A/B compare
with `--mesh-preprocess yuv` or `rgb`. No interpolation mode is advertised
as scientifically superior without measurement.

Telemetry adds ROI width/height, actual padded square size, exact stage
factor, padding, first-stage resize, final resize and color conversion wall
times. These component timings are nested inside aggregate mesh_preprocess
and must NOT be added to it. Mesh timing sums across faces; component
rolling means include only frames where that component ran. The synthetic
benchmark compares all three modes on identical aligned input geometry and
includes 1440 square vs clipped 1440 square to distinguish padding cost.

```bash
python3 -m unittest discover -s tests -v
python3 bench_mesh_preprocess.py
# stop any previous capture application first
python3 main.py --ai mesh --no-archive --mesh-preprocess staged --duration 180
# baseline with exactly the previous direct method, same live scene:
python3 main.py --ai mesh --no-archive --mesh-preprocess yuv --duration 180
```

Keep `--cv-threads 1` for the first A/B to isolate resize changes. Evaluate
one face at the same distance and then multiple faces. No laptop install,
recording change, Hailo scheduler change or across-frame AI pipeline overlap
in this revision. Development tests: 21 passed, 3 real OpenCV tests skipped
in the environment without cv2. Real Pi latency/landmark quality pending.

### Edge v0.3.3 — opt-in within-frame CPU/Hailo overlap

User's v0.3.2 live snapshot (archive off): one detected face, 14.92 capture
and AI FPS, 10.04 ms mean mesh preprocessing, 68.72 ms mean total,
73.05 ms P95 total, 23.4% aggregate CPU average, 898 MiB RAM, 41.4°C.
For three faces, the user reported ~13 FPS and showed a 12.97 FPS snapshot.
These are exploratory snapshots with different scene geometry, not a
controlled same-subject benchmark.

The serial path is unchanged in model order: pose -> SCRFD -> each
face's CPU preprocess and Hailo landmark call. With `--mesh-overlap`,
the scheduler runs SCRFD first, copies only exact-frame 4K face ROIs,
dispatches those private CPU-only crops into a reusable bounded thread
pool, and runs the pose model on the original inference-owner thread
while crop resize/color work is underway. Then it consumes the prepared
inputs in the original selected-face order and runs the mesh model.
The same process and owner thread still exclusively own every HailoRT
model call. No concurrent VDevices, no across-frame task accumulation,
no extra face drops, no stale overlay. Thread count is 1–4, default 2
when overlap enabled. All tasks from one frame finish before the next
frame begins. The pool shuts down before Hailo model contexts.

```bash
python3 -m unittest discover -s tests -v
# Control: same v0.3.2 staged path, one OpenCV thread
python3 main.py --ai mesh --no-archive --cv-threads 1 --duration 180
# Experiment: CPU mesh preparation overlaps owner-thread pose invocation
python3 main.py --ai mesh --no-archive --cv-threads 1 --mesh-overlap --mesh-workers 2 --duration 180
```

Compare the same scene, face size/count, camera settings and test duration.
Do not use multiple OpenCV native threads in the first trial (would
confound the CPU pool experiment). `mesh_prepare_wait` is the sum of
owner-thread waits on prepared inputs; ready-after-pose counts completed
CPU futures when pose stage exits, and `mesh_dispatch` is submission wall
time. `mesh_preprocess` remains SUM of per-face task wall times and may
overlap across threads and with Hailo; do not add overlapping stage timings
to estimate throughput. Compare actual total stage time/P95, FPS, skips,
CPU, pose/face inference times and landmark presence/geometry. Model order
is changed in overlap mode, so effects include possible Hailo scheduling
and CPU/PCIe contention. Improvement is not guaranteed. No software
installation on laptop, recording change, cross-frame AI async scheduling,
or tracking changes.

Development tests: 24 passed, 3 real OpenCV tests skipped in the
environment without cv2. The synthetic barrier test demonstrates two
CPU preparation tasks can overlap the owner-thread pose call; it also
checks owner-only Hailo mock calls, same exact frame, ordered results,
and no processing of expired slots. Actual hardware performance untested.

### Edge v0.3.4 — camera-paced engine and small-face measurement

The v0.3.3 exploratory two-face snapshots with 2 and 3 mesh workers were
13.97 and 13.99 AI FPS, 23.9% and 27.2% average aggregate CPU, 67.78 and
69.17 ms mean model pipeline time, 72.83 and 74.38 ms P95 respectively.
Different ROI sizes mean this is not a controlled worker-count benchmark.
Use two workers for the next controlled test.

Changes:
- At requested AI FPS equal to camera FPS, the latest-frame input now
  drives the worker without an additional software frame period. Idle
  frame polling is 1 ms instead of 5 ms. For lower requested AI FPS the
  limiter remains active. `--ai-pacing legacy` restores the old timing.
- Opt-in `--detector-preprocess yuv` resizes the native I420 Y, U and V
  planes before converting the resized image to RGB, rather than converting
  the full 720p preview first. Same 640x640 detector size, RGB letterbox
  padding and aspect-preserving coordinates (even resize dimensions).
  Chroma sampling/clipping may differ; no quality or throughput guarantee.
- `--face-grid 2` (mesh mode only) runs the global face detector plus
  four overlapping 4K I420 tiles copied from the exact same camera frame.
  Each tile spans about 60% of source width/height; at 3840x2160 that is
  2304x1296, producing roughly 1.67x linear model-face scale relative
  to the global pass. Map boxes/points back to full-frame coordinates
  and apply global IoU NMS. Single Hailo owner and existing mesh budget
  are unchanged. Expired tile frames explicitly fall back to the global
  pass; possible missed or duplicate faces still need manual assessment.
  Four extra SCRFD calls and CPU resizing will cost time, so this is a
  *quality measurement mode*, not a guaranteed real-time improvement.
- Status JSON exposes approximate sustained FPS over the latest 30
  one-second intervals, exact-frame global/final detection counts, tile
  calls/expiry, per-detection source short side in pixels, and size bins.
  Current viewer is intentionally unchanged.
- `bench_engine.py` reads only local JSON telemetry and prints interval
  stage counts, skip deltas, and sampled face/mesh diagnostics. It saves
  no images or files. Counts matching a manually entered scene count
  are not precision or recall; the sampled latest result is not every
  camera frame. No inferred emotions or student performance scores.

Run the existing camera on the Pi only, with recording disabled. Keep
the same lens, lighting, two subjects/positions and duration.

```bash
cd edge
python3 -m unittest discover -s tests -v
# Run each separately; stop the previous engine before the next command.
# A: legacy pace and RGB-first control
python3 main.py --ai mesh --no-archive --mesh-overlap --mesh-workers 2 --cv-threads 1 --ai-pacing legacy --detector-preprocess rgb
# B: camera-paced RGB-first
python3 main.py --ai mesh --no-archive --mesh-overlap --mesh-workers 2 --cv-threads 1 --ai-pacing camera --detector-preprocess rgb
# C: camera-paced YUV-first
python3 main.py --ai mesh --no-archive --mesh-overlap --mesh-workers 2 --cv-threads 1 --detector-preprocess yuv
# D: optional quality test from a fixed distance; slower by design
python3 main.py --ai mesh --no-archive --mesh-overlap --mesh-workers 2 --cv-threads 1 --detector-preprocess yuv --face-grid 2
```

For each test, allow the engine to warm up, then open a second SSH terminal:
```bash
cd ~/JRMicroVision-edge/edge
python3 bench_engine.py --seconds 60 --expected-faces 2
```

Keep the same configuration for the 2, 4, 6 and 8 m comparison of C vs D.
Compare detection counts and source pixel sizes, manually verify
duplicates/misses and geometry, capture/preview/AI sustained rate, skips,
mesh acceptance, tile expiry, mean/P95 latency and temperature. Do not
infer a useful minimum face size solely from the 48 px mesh gate; that
is an engineering threshold, not a validated accuracy threshold. Test
with consenting participants. No visual redesign, heatmap change, tracking,
asynchronous Hailo calls, or recording changes in this revision.

Development: 30 tests passed, four real OpenCV tests skipped (no cv2 in
development environment). Model execution and latency must be evaluated
on actual Pi; no camera/Hailo test here.

### Edge v0.4.0 — lightweight MicroVision workbench

This release is a viewer-only update over the v0.3.4 engine. The known
v0.3.4 60-second exploratory run achieved 15.00 capture/preview Hz,
14.85 AI Hz and nine skipped AI frames with a changing face count (not
a controlled constant-two-person benchmark). No camera, model, worker,
shared-memory, Hailo scheduler, motion measurement or recording code is
changed. The HTTP status version is bumped to v0.4.0.

The camera is the primary surface. Overlay styling is adapted from the
repository's original RunPod scientific HUD: slim pose paths and joints,
body and face corner brackets, dense facial points with subtle eye/lip
contours on larger faces. Colors indicate geometry type, not identity,
emotion or confidence. There are no persistent subject IDs yet.

- Native-resolution two-canvas viewer: the JPEG is drawn once and its
  ImageBitmap closed immediately; the overlay is separately clearable.
  Canvas backing buffers are resized only if the decoded resolution
  changes. No external CSS/JS libraries, WebGL shader, per-frame DOM
  rebuild or extra video re-encoding. Pose paths/joints are batched.
- Pose, Face, Mesh and Motion can be individually toggled. The overlay
  never uses metadata that does not match both the frame ID and sensor
  timestamp. Stale/disconnected frame geometry is cleared.
- Motion is opt-in; only when enabled does the browser request /motion
  at approximately 5 Hz. A reusable low-resolution heat canvas converts
  the already measured grid into a smoothly interpolated display.
  Its fixed visual range is 0–40%+ changed luma pixels. This is display
  interpolation, not extra spatial resolution or an emotion estimate.
  Heatmaps are shown only for recent, non-future motion samples (up to
  12 frame IDs apart), so they are not necessarily exact-frame maps.
- The status strip uses sustained stage rates where available. Detailed
  tables, CPU cores, mesh counters and telemetry JSON remain available
  under Diagnostics and are built only when open. Polling pauses while
  the tab is hidden (after any outstanding request completes).
- Fullscreen keeps the overlay controls accessible. No laptop software
  installation, recording, identity tracking or emotion labeling added.

Run the same v0.3.4 benchmark settings:

```bash
cd ~/JRMicroVision-edge/edge
python3 main.py --ai mesh --no-archive --mesh-overlap --mesh-workers 2 --cv-threads 1 --detector-preprocess yuv
# In a second SSH terminal, if desired:
python3 bench_engine.py --seconds 60
```

Open the same LAN viewer address. Use Diagnostics for the old engineering
tables. Compare actual browser responsiveness and Pi telemetry with the
old version under the same scene and client load; compositing is not
guaranteed faster on every browser. Pi RAM headroom alone does not
increase rendering or inference throughput, and full-resolution video
remains unmodified on the Pi.

Development checks: 30 Python tests passed (four OpenCV-dependent tests
skipped); Node tests validate packet identity, buffer resize gating,
overlay toggles, motion freshness and disconnect handling; mock HTTP
serves a live JPEG with the new page. A full desktop-browser layout and
Pi/Windows performance trial are still required.

```bash
# Optional developer-only JS checks; no Node required on Pi for runtime.
node tests/test_viewer.cjs
```

### Edge v0.4.1 — light workbench and per-face activity

A white/light dashboard with the same video-first corner brackets, pose
and dense meshes. Below the video, detected face cards show the current
matched-preview crop, temporary track code (F01, F02, ...), mesh
availability, current measured facial motion, a 10-second trend, and
eye/mouth opening ratios. Colors and track codes do not imply identity,
emotion, engagement or performance. No recordings or extra camera streams.

The Pi inference owner now measures short-lived, anonymous geometric
tracks using bounding-box IoU and centroid consistency. A track expires
after 450 ms without observation; ambiguous associations retire the old
history and start a new code. This is not biometric recognition, and
frequent occlusion/crossings can still swap or reset IDs. No names, face
embeddings or cross-session identifiers. State is bounded by 256 tracks
and 64 chart points per track; history is limited to 10 seconds, sampled
approximately at 5 Hz. A gap or invalid mesh produces missing values,
not zero activity, and breaks the line. Tracking is for currently visible
observations; the browser removes missing face cards when it refreshes.

Motion is the mean displacement per second of selected eyelid, brow and
lip landmark positions after 2D translation, scale and in-plane roll
normalization using eye corners 33 and 263. Units: percent of eye-corner
distance per second. This is a descriptive image-space measure, not a
micro-expression/emotion classifier; out-of-plane head motion, perspective,
occlusion and model noise confound it. Eye and mouth numbers are existing
gap-to-width ratios expressed as percentages (eye value is the average of
two valid eye ratios). Neither is a measure of affect or engagement.
No motion value until two valid successive observations within 250 ms.
No filling or interpolation across missing landmark observations.

All matching, motion and scalar history are computed on the Pi. The
browser receives those results in the same exact-frame metadata packet,
reuses card elements by track code, and refreshes cards at most about
5 Hz. Thumbnail crops reuse the decoded preview canvas; no additional
JPEG streams or face crops from the Pi. Off-screen thumbnail/chart draws
pause using IntersectionObserver if supported. All visible motion charts
share an explicit automatically chosen vertical scale, with gaps for
missing values. The main overlay remains independent of the cards.

No changes to the camera configuration, Hailo models, mesh selection
budget, shared-memory ring, archive or motion-grid worker. The additional
`face_activity` timing is included in total inference latency and the
benchmark. Face tracking is intentionally simple and not validated for
crowded scenes. Pi performance and accuracy are pending field testing.

```bash
cd ~/JRMicroVision-edge/edge
python3 main.py --ai mesh --no-archive --mesh-overlap --mesh-workers 2 --cv-threads 1 --detector-preprocess yuv
# Optional separate terminal after warmup:
python3 bench_engine.py --seconds 60
```

Development checks: 36 Python tests passed, four OpenCV tests skipped;
Node viewer checks cover temporary ID card reuse/removal, missing-value
chart gaps, packet identity and stale frame gating. A synthetic 200-face
fixture with 64 meshes and 10-second histories encoded below the 2 MiB
metadata slot limit; this is a representative size check, not a full
classroom throughput guarantee. Actual visual layout and browser/Pi
performance need a live test. Only observe consenting participants on
the trusted LAN; no emotion or student scoring inference.

### Edge v0.4.2 — compact top telemetry, larger face cards

Viewer-only refinement of v0.4.1. The six system metrics and collapsed
Diagnostics are now above the live camera in a compact strip. Below
the camera, the card grid has a larger minimum width (356 CSS pixels,
responsive to the viewport), a face crop taking about 44% of the card
width, larger typography for the track code and geometry values, and
a wider/taller activity chart. The crop backing canvas is 192x192
instead of 80x80. It is still an aspect-preserving crop of the same
decoded preview, not a separate 4K face stream; enlarging the crop does
not improve the available source detail for distant faces.

No changes to model execution, tracking, measurement definitions,
camera, ring, transport or card refresh cadence. Cards retain the
5 Hz and offscreen draw gating. Node checks verify the new layout
order and that the larger image canvas preserves crop geometry. Real
browser layout and performance on the user's laptop still need checking.

### Edge v0.4.3 — opt-in visual-expression classification experiment

The model experiment adds seven normalized visual expression-category
bars to each currently visible face card: Angry, Disgust, Fearful, Happy,
Neutral, Sad and Surprised. These are model output categories, **not**
measurements of internal emotion, engagement, attention, personality or
student performance. They are not calibrated probabilities; the
"Uncertain" threshold (highest normalized score below 0.55) is only a
display heuristic. Use consenting participants in supervised tests; the
experiment is disabled by default and requires mesh mode and no archive.
Do not use these outputs to evaluate or score people in the classroom.
No expression history is recorded, and temporary track association can
still switch or reset under occlusion.

Model: OpenCV Zoo MobileFaceNet (Apache-2.0 model directory, about 4.79 MB).
The public model reference supplies the 112x112 RGB alignment target,
normalization, input/output names and seven class ordering. The reference
uses argmax; the display normalizes probability-like outputs directly
or otherwise uses softmax of activations in auto mode (chosen on first
sample), with explicit overrides `--expression-score-mode logits` or
`probabilities`. This normalization is uncalibrated; confirm the correct
output contract on the device before relying on experimental results.

Install the pinned model on the Pi (verified SHA256 from the public
model pointer; no network access is required at runtime):

```bash
cd ~/JRMicroVision-edge
mkdir -p models
curl -fL --retry 3 -o models/facial_expression_recognition_mobilefacenet_2022july.onnx \
  https://huggingface.co/opencv/facial_expression_recognition/resolve/b473270576eabddaacffd08adb4bed27b3fc54e6/facial_expression_recognition_mobilefacenet_2022july.onnx
echo '4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9  models/facial_expression_recognition_mobilefacenet_2022july.onnx' | sha256sum -c -
cd edge
python3 bench_expression.py
```

The smoke test checks checksum, OpenCV CPU DNN input/output and latency
on a synthetic tensor, not expression accuracy or actual camera latency.
When it works, test a single consenting face first:

```bash
python3 main.py --ai mesh --no-archive --mesh-overlap --mesh-workers 2 \
  --cv-threads 1 --detector-preprocess yuv --expression-experiment --expression-fps 3
```

Separate single-threaded CPU worker; no new Hailo model, VDevice or
inference-owner waiting. At most 3 crop classification attempts/second
by default (global, shared fairly between eligible temporary tracks).
The worker reads only the latest result when ready; it uses the exact
full-resolution ring frame, copies one I420 ROI, reduces it to 192x192
RGB using the existing staged mesh preprocessing, and aligns to 112x112
using the five SCRFD points. Quality gates require a current accepted
mesh, valid points, source-face short side >=96 pixels by default, and
alignment residual <=12 model pixels (engineering thresholds, not
validated accuracy guarantees). Expired frames are skipped; no queues
or old crops are substituted. The expression scores are separate from
the exact-frame analysis packet, with original sample frame ID and
sensor timestamp, displayed only for the current temporary track with
a non-future sample age <=2.5 seconds. Scores are not interpolated;
bars are hidden when no valid sample. The worker reports a heartbeat
when idle, and model load/run failures disable the experiment and
report an error without intentionally stopping the main engine.

The existing status strip remains light; per-face bars use neutral
colors. Diagnostic stage "expression" reports actual classified crops/s,
last crop+preprocess+infer time and failure status. `/status` includes
experiment state and attempt/expiry/alignment counts. The local
benchmark prints these as well. At 3 total attempts/s, 1 face can
receive up to 3 updates/s, 3 faces about 1 each (if valid and feasible).
Many faces may have no recent result due to the global budget. Do not
interpret missing results as a neutral expression.

References:
- https://github.com/opencv/opencv_zoo/tree/main/models/facial_expression_recognition
- https://github.com/opencv/opencv_zoo/blob/main/models/facial_expression_recognition/facial_fer_model.py
- https://huggingface.co/opencv/facial_expression_recognition/blob/main/facial_expression_recognition_mobilefacenet_2022july.onnx

Development: 42 Python tests passed (4 real OpenCV tests skipped); Node
viewer checks include non-future and non-expired samples, disabled mode,
and matching track card. Mock CPU worker tests verify exact crop and
expiry handling. The actual ONNX model, OpenCV runtime, Pi load and
face-expression accuracy are not tested in the development environment.

### Edge v0.4.4 — categorical expression bar colors

Presentation-only update from v0.4.3: each of the seven visual-expression
model categories has a fixed CSS color, with slightly thicker rounded bars.
The winning category uses bold text rather than overriding its color.
Colors are categorical visual guides, not valence/engagement measurements.
Existing labels, numeric scores, sample age, validity gates, card layout,
frame rates, model scheduling and all inference code are unchanged.
The server version string is updated; no additional model or dependency
is required. Use the same v0.4.3 launch command and refresh the browser.

### Edge v0.5.0 — laptop Session Recorder (experimental)

**Use only for a consented research session.** Start requires explicit
participant-consent confirmation. No automatic Start, identity recognition,
student scoring or interpretation of model categories as internal emotions.
The Pi holds transient data in RAM only; the laptop writes files. Keep the
recording directory private, apply research retention rules, and do not
upload it to GitHub. The direct Ethernet link is assumed private: the
recording endpoints require a random per-run bearer token, but the existing
live preview/status are still HTTP without authentication or TLS. Do not
bind this to a public network or forward ports. The control server binds only
to loopback and rejects cross-origin writes.

#### Deploy on Raspberry Pi

Stop the previous engine and switch branches:

```bash
cd ~/JRMicroVision-edge
git fetch origin
git switch edge-v0.5.0
git pull --ff-only
cd edge
python3 main.py --ai mesh --mesh-overlap --mesh-workers 2 --cv-threads 1 \
  --detector-preprocess yuv --expression-experiment --expression-fps 3 \
  --recording-enabled --record-buffer-mib 128
```

Do not add `--no-archive` in recorder mode. The model files installed in
v0.4.3 are reused. Copy the **recorder access token** printed by the Pi
into the laptop prompt (do not post it publicly). This enables the 4K JPEG
encoder and history even when the laptop is not currently recording.
To return to the lower-load preview-only setup, use the old command with
`--no-archive` and omit `--recording-enabled`.

#### Deploy on Windows laptop

If this repository is not already cloned locally:

```powershell
git clone -b edge-v0.5.0 https://github.com/jrcoreid-repo/JRMicroVision.git JRMicroVision-edge
cd JRMicroVision-edge\edge
py -3 recorder_service.py
```

If already cloned: fetch/switch/pull the same branch first. Python 3.10+
and Git are needed for development; no GPU or extra Python dependencies
for acquisition and CSV. Paste the token at the hidden prompt. The service
opens `http://127.0.0.1:8765/` (not the direct Pi viewer). Optionally choose
another destination, e.g. `py -3 recorder_service.py --root "D:\MicroVision_Records"`.
The root defaults to `~/JRMicroVision_Records` on the laptop. Use the
Start/Stop controls, confirm participant consent and choose the segment
length (default five minutes). Refreshing/closing the browser does not stop
the local background recorder. Keep the laptop service running through
postprocessing; Ctrl+C requests a graceful stop and waits for finalization.
Recording does not need to begin until the actual experimental session.

For automatic rendered MP4, install Pillow (`py -3 -m pip install Pillow`)
and make an FFmpeg build with libx264 available on PATH (`ffmpeg -version`).
Restart the laptop service; the optional Auto-render checkbox is enabled
when Pillow and FFmpeg are detected. Clean MKV and automatic CSV work
without either dependency. To render a previous completed session:

```powershell
py -3 export_session.py "D:\MicroVision_Records\SESSION_FOLDER" --render
```

#### Data and bounded transport

The Pi's network worker retains an optional history, capped by an
accounted 128 MiB payload/overhead budget and 4096 events (not the total
process RSS). The 4K JPEGs and AI/motion/expression/status packets are
published independently; slow clients never wait inside the writer.
The laptop fetches from a cursor over HTTP with a single writer, starts
after the current cursor, and excludes known pre-start frame IDs and
cached pre-start model samples. No five-minute RAM accumulation.
This is **not guaranteed lossless**: the existing producer slots use
latest-only semantics and can drop IDs before history publication; the
bounded history can also overwrite old events. History event gaps and
source sequence gaps are separate. Analysis/motion source ID gaps may be
intentional sampling. Camera losses before frame IDs are assigned are
not observable. If a connection fails, retry from the last saved cursor
for up to 15 seconds; a changed run/token stops the session, not a silent
cross-engine join. Stop finalizes accepted frames; unconsumed events at
the stop boundary are not claimed saved. Disk reserve defaults to 2 GiB
(configurable using `--min-free-gib`); low reserve finalizes a normal
stop with a recorded reason; automatic exports are deferred until space is freed. Write/runtime errors leave an incomplete
manifest and a `.partial` part for manual recovery.

```text
JRMicroVision_Records/SESSION/
  session.json                  # source config, run ID, part index, counters
  part_0001/
    clean_4k.mkv               # original MJPEG, variable camera PTS in ms
    frames.csv                  # frame ID, sensor ns, PTS, JPEG offset/size
    events.jsonl                # analysis, motion, expression, telemetry, gaps
    rendered_1080p.mp4          # optional after Stop
  part_0002/ ...
  data/                         # generated automatically after Stop
    frames.csv, observations.csv, poses.csv, faces.csv
    facial_landmarks.csv.gz, facial_motion.csv, expression_scores.csv
    motion_heatmap.csv.gz, telemetry.csv, stages.csv
    pipeline_latency.csv, history_gaps.csv
```

Each part rolls over on the **Pi event publication clock** (not camera
restart) at the configured interval; frames and metadata near boundaries
can be in neighboring parts. Source nanoseconds and frame IDs remain
authoritative, and laptop receipt UTC is a separate clock, not precise
acquisition time. MKV uses one MJPEG keyframe cluster per source JPEG,
millisecond PTS and final duration; no additional video encoding or cue
index during recording. For conventional indexed playback optionally remux
with FFmpeg. Each part is renamed from `.partial` only after flushing and
closing; a partially written file is not declared complete. The CSV
export streams over completed parts and deduplicates expression samples
by original source frame. Missing measurements remain blank. Dense
mesh uses one compressed wide row per accepted face/frame, 468 XYZ
triples (not millions of rows of repeated point metadata). Pose indices
are per frame, not identities; face tracks are temporary and can swap
or disappear. All normalized geometry includes its source frame ID.
The visual expression category scores are experimental and uncalibrated.
The recorder does not retain the rolling activity-history array, only
current measurements. Motion heatmaps and actual model-category samples
remain in the dataset; they are not composited into the v0.5.0 rendered
MP4, which shows exact-frame pose, face and mesh geometry at up to 1080p.
Missing/mismatched AI results render clean frames. No GPU needed, but
MP4 rendering may take substantial time and disk space.

Testing: 47 Python tests passed (4 real OpenCV tests skipped), existing
Node viewer tests passed, synthetic 320x180 HTTP end-to-end test captured
108 frames across two 5-second parts with zero history/video ID gaps;
ffprobe verified clean MJPEG MKV and rendered H.264 MP4 and decoding.
Physical Pi + Hailo + 4K + expression + recorder throughput, Windows UI
and multi-hour recording remain **unvalidated**. Test a short consented
session first, compare capture/jpeg4k/AI FPS, gaps and disk health to
v0.4.4 before longer sessions.

### Edge v0.5.1 — dual-resolution archive and opt-in interval face photos

Update **both** Pi and laptop to `edge-v0.5.1` before running a session.
Same commands as v0.5.0 above, replacing the branch name with v0.5.1,
and using the new per-run recorder token. Keep `--recording-enabled`.
The older v0.5.0 receiver does not understand the new preview event kind.

The recorder now archives the existing 720p JPEG encoder output as
`preview_720p.mkv` plus `preview_frames.csv`, alongside `clean_4k.mkv`
and its independent index. No second preview encoder is started. This
is the encoded clean preview source, **not a browser screen recording**:
the viewer may display a subset due to matching/network timing. Each
archive preserves its own source frame IDs, sensor_ns, PTS ms and JPEG
offset/length, with actual dimensions in the manifest (normally
3840x2160 and 1280x720). Both roll over using the same five-minute
publication-clock segment. The byte budget remains 128 MiB by default
for the combined recorder history, so adding preview bytes reduces
retention time and increases LAN/disk traffic. UI shows each stream's
saved frame count and ID gaps separately. Total saved MB includes both
video streams. Data export adds a session-level `preview_frames.csv`.

After Stop, choose render at 720p, 1080p, or both (the selectable default
when auto-render is available). The 720p output reads the archived
preview, and the 1080p output reads the clean full-resolution archive.
Both use exact frame ID and sensor timestamp to draw pose/face/mesh
geometry, leaving unmatched video clean. The outputs are
`rendered_720p.mp4` and/or `rendered_1080p.mp4` per part. These are
video overlays, not recordings of the entire web dashboard. No second
inference run and no rendering during acquisition. Optional MP4 requires
Pillow and FFmpeg; two renders will take longer than one.

**Separate face photographs** are OFF by default. Select the separate
participant-consent checkbox and a 5, 10, 30 or 60 second interval
(default 10 seconds when enabled). The export happens locally **after
recording** using the original full-resolution JPEG and same-frame
face boxes, never a downscaled preview or stale detection. At each tick
it samples all eligible face boxes in the first available exact matched
observation; ticks are at least the selected interval apart. Faces
smaller than 64 source pixels on the short side are skipped; crops have
no added margin, are resized only downward to max 512 pixels on the
long edge, and are encoded as JPEG. Photos appear in
`face_samples/part_XXXX/frame_N_face_N.jpg`, with `face_samples/index.csv`
(frame, sensor time, temporary track ID if available, detection score,
pixel bounds, saved dimensions and filename) and `summary.json`.
A new face appearing between ticks is not guaranteed a photograph.
The interval is global, not per identity, and there is no face
recognition, persistent identity or emotion labeling. Pillow alone is
needed for photos. Both general recording consent and explicit
separate photo-export consent are required; the choice is stored in the
session manifest. Do not share identifiable images beyond the consented
research purpose; keep them outside the repo. Old sessions cannot
retroactively export photos using this command if the photo-export
option was not recorded at Start.

```text
SESSION/
  part_0001/
    clean_4k.mkv
    frames.csv
    preview_720p.mkv
    preview_frames.csv
    events.jsonl
    rendered_720p.mp4         # optional
    rendered_1080p.mp4        # optional
  part_0002/ ...
  data/
    frames.csv
    preview_frames.csv
    ...                     # all v0.5.0 CSV data
  face_samples/             # only if separately enabled at Start
    index.csv
    summary.json
    part_0001/frame_000000011_face_000.jpg
```

The recording remains usable independently of postprocessing; a failed
postprocessing stage leaves originals intact. For offline re-export
after solving a dependency/storage problem:

```powershell
py -3 export_session.py "D:\MicroVision_Records\SESSION_FOLDER" --render --render-preview --face-samples
```

Omit any unwanted flags. The `--face-samples` flag requires the original
session manifest to have opted into the photographs. CSV is always
exported. Completed outputs are not overwritten; preserve/remove partial
outputs deliberately before retrying. Recording or derived photo/video
content must not be checked into the repository.

Tests: 49 Python tests passed (4 real OpenCV skipped), Node viewer
regressions passed. Synthetic frame/metadata test verified exact JPEG
offsets, preview index, consent rejection, 10-second photos across
parts, exclusion of small/mismatched boxes, and H.264 output from the
preview archive. Mock HTTP test captured 107 frames in each video
stream over two parts, with zero known video/event gaps, and generated
four valid MP4 files. The physical Raspberry Pi 4K/720p concurrent
archive, Hailo workload, real Windows visual layout, and long-duration
performance remain to be tested.

### Phase 3 — laptop archive (legacy client)

Copy only `edge/record_client.py` to a Windows laptop with Python 3 or clone the repository there. No pip dependencies for this client.

```powershell
py record_client.py --url http://10.77.0.2:8000 --out recordings/session01 --seconds 60
# Add --metadata when AI is enabled to save analysis.jsonl independently.
```

The output folder must be new. JPEGs are preserved without a second encode; frames.jsonl stores sequence and sensor nanoseconds, with explicit internal sequence gaps. The optional analysis.jsonl has independent latest-result gaps and same frame IDs for joins; no assumption that every video frame has AI. **This is not a guaranteed lossless recorder**: latest-frame transport can drop items, camera-level losses before ID assignment are not counted, and no MP4 timeline/export is implemented. Sensor timestamps should be used to diagnose timing. A dedicated recording ring, throughput test, and ordered muxer are future research work.

## Test on a generic computer

```bash
cd edge
python3 -m unittest discover -s tests -v
python3 main.py --mock --host 127.0.0.1 --width 640 --height 360 --preview-width 320 --preview-height 180 --fps 10 --ai-fps 10 --duration 30
```

Mock mode uses NumPy and Pillow, no Pi/Hailo/OpenCV. Open http://127.0.0.1:8000/.
The mock only checks IPC, network, JPEG and motion plumbing. Unit tests cover shared slots, exact-ID/timestamp synchronization and ring overwrite, I420 crop/padding, ROI mapping, model output shapes, budget/expiry, profiling, NMS and synthetic HEF-shaped decoders. No camera, real HEF execution or Pi thermal/throughput has been tested in the development environment; v0.2 dual-model and standalone landmark HEF were tested on the user's Pi.

## API

- `GET /`: lightweight viewer.
- `GET /frame?after=N`: binary little-endian uint32 JSON header size, UTF-8 JSON header, JPEG. Matching pose/face metadata under analysis or null.
- `GET /archive?after=N`: same envelope, full-resolution clean JPEG.
- `GET /analysis?after=N`: latest JSON AI result.
- `GET /motion`: latest sampled grid JSON.
- `GET /status`: process counts, skips, last duration, progress age, approximate interval FPS/Hz, encoded throughput, system memory and CPU per-core samples. Network Hz is polling frequency, not encoded FPS.

Long polls return HTTP 204 after ~1 second if there is no new item. No authentication; keep on private trusted network. Do not use data to assign student scores or infer private mental states.

## References

- Raspberry Pi Picamera2 documentation: https://github.com/raspberrypi/picamera2
- Model zoo Face Landmarks Lite contract: https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/cfg/networks/face_landmarks_lite.yaml and https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/cfg/alls/generic/face_landmarks_lite.alls (embedded normalization and presence sigmoid); coordinate convention: https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/core/postprocessing/landmarks_postprocessing.py
- HailoRT Python bindings: https://github.com/hailo-ai/hailort
- Reference decoder mathematics for the model families: https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/postprocess/cpp/yolov8pose_postprocess.cpp and https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/core/postprocessing/face_detection/scrfd.py
