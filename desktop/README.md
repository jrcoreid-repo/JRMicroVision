# JR-CORE MicroVision Desktop v0.2.0-dev

Native Qt operator console for the Raspberry Pi / Hailo jrcore-edgeAI v0.6.x protocol.
Compact workspace update to the experimental native desktop, not a finished Windows release.
No WebView2, Chromium, browser tabs, local web server, or AI model execution
on the laptop. The existing browser dashboard remains available for debugging.

## Development: estimated head orientation
- The edge mesh worker calculates camera-relative pitch/yaw/roll with six
  dense landmarks and a generic 3D face template, on CPU. Default approximate
  horizontal FOV is 70 degrees (assumption, not measured); configure
  `--head-pose-hfov` for the lens or `--head-pose-calibration` with JSON
  resolution, camera_matrix and distortion. `--no-head-pose` disables it.
  The result is rejected for small (<64 source pixels), invalid or high-error
  fits, and extreme angles. Timings appear as head_pose.
- Desktop receives only exact-frame orientation data and projected normalized
  axes; thin red/green/blue lines are independently toggleable via Head.
  Face cards show P/Y/R with approximate marker; no laptop PnP dependency.
  CSV exports include head_pose.csv (mode, status, fitting error, angles);
  report adds per-track charts, and annotated render draws the same axes.
  Old engines/sessions have no head-pose overlay. Generic geometry and
  uncalibrated optics limit accuracy; not a gaze/attention measurement.
  Physical calibration, accuracy and Pi performance still require testing.

## Development: independent Analysis & Render

This source-only branch intentionally does not build or publish an installer.
Run `python desktop/app.py` from the repository with desktop requirements
installed. It remains compatible with existing jrcore-edgeAI v0.6.x devices.

- Start recording saves the original segmented 4K MJPEG video, event and
  frame indexes, complete CSV exports and optional separately consented face
  crops. Stop no longer renders or calls a video encoder. CSV and photo
  export run on the laptop in background as each archive segment closes
  (default 1 minute); only committed segments are read, with cross-segment
  exact timestamp matching. Finalization waits for the remaining work.
  Throughput depends on face count, disk speed and laptop CPU.
- **Analysis & Render** is available even when disconnected. Open the
  completed folder containing session.json, choose report-only or report
  plus annotated MP4, and start. An independent worker uses local files;
  new recording is blocked while this dialog runs. Disconnect the device
  first for the lowest laptop load. Correctly timestamped observations are
  joined to source frames; frames without a matching observation stay clean.
- Results are saved beneath `analysis_results/report/index.html` (offline
  HTML with separate SVG charts, JSON summary, and per-track summary CSV)
  and `analysis_results/rendered/part_XXXX/rendered_1080p.mp4`. View report
  on demand; no local server is required. Original video, source CSV and
  face crops remain intact. Plots summarize saved samples, not emotions or
  student evaluation. Missing observations are kept missing. Existing
  report and completed MP4s are reused; Stop after current segment keeps
  finished outputs. For a fresh analysis or audio changes, rename the
  analysis_results folder before reopening. If an export fails, preserve
  or rename its .partial/work outputs before retrying.
- The offline report now adds a shared first-archive-frame timeline:
  one-minute movement heatmap, per-minute room heatmaps with a common scale,
  observed visual expression score heatmap (equal weight per observed
  temporary track), observation coverage and downloadable
  `classroom_minutes.csv` / `spatial_motion_minutes.csv.gz`.
  Scores are experimental model outputs, not a measure of emotion or
  engagement, and missing observations are not fabricated.
- Optional timestamped PCM16 WAV sidecars produce an audio waveform,
  RMS/peak level chart, `audio_levels.csv` and `audio_gain.csv`. The
  level logs contain one-second blocks, sample indexes/counts, nominal
  timestamps, min/max PCM, RMS/peak dBFS, clipping and silence flags;
  original WAVs are untouched. The gain CSV reads only explicitly
  applied events from a future per-part `audio_controls.csv`
  (sensor_ns,input_gain_db,software_gain_db,status=applied).
  No gain is estimated from amplitude. Missing audio/gain is shown as
  unavailable, not zero. Sidecar times are nominal-rate estimates until
  hardware sync/drift is validated. No FFT or speech analysis.
  Pre-v2 cached reports are automatically preserved in
  `report_previous_NNN` and upgraded without rerendering existing MP4s.
  To regenerate a current report after changing its source sidecars, rename
  only `analysis_results/report` and run report-only mode again.
- The live camera column now has a compact 49px native waveform/level monitor.
  It draws only real bounded envelope/level snapshots from a future transport.
  A small Audio Signal label replaces the header, with source state in the
  tooltip/settings dialog. Without audio the meter is empty and there is no
  animation, FFT, microphone capture, extra dependency or network request.
  The dark mixer-style monitor matches the video surface; Audio settings
  sits next to Camera settings with a matching adjustment icon and
  exposes a disabled gain-control design until the device reports an
  actual supported gain and provides an acknowledged control API. No
  fake applied gain, raw PCM alteration or automatic gain control.
- Audio ingestion is not yet enabled on the device. The Windows offline
  renderer accepts optional `part_XXXX/audio.wav` (PCM WAV) alongside
  `part_XXXX/audio.json` containing
  `{"clock":"camera_sensor_ns","start_sensor_ns":1234567890}`. The
  timestamp is the first PCM sample in the same camera sensor clock as the
  frame index, not wall-clock time or packet arrival. The renderer trims or
  delays audio to align the first video frame and pads/trims to the video
  span; source WAV is not modified. Without a sidecar the segment is
  silent. A missing/invalid half-pair fails clearly rather than guessing.
  No automatic recording, microphone access or real microphone sync is
  claimed yet. Future edge audio transport must preserve timestamps,
  explicit audio consent, bounded buffers, segment boundaries, gaps and
  clock drift; integration needs hardware validation.

## Windows v0.1.10 hotfix

FFmpeg uses CREATE_NO_WINDOW on Windows with redirected standard streams.
The existing post-recording rendering status remains visible in the GUI,
and encoding errors are propagated to the recorder's error state. No codec,
output format, recording data, or Pi engine changes. The packaged smoke
test now invokes FFmpeg with the same hidden-process helper.

## Compact workspace (v0.1.9)

Overlay toggles are grouped at the left of live video; fullscreen and camera
settings are at the right. Recording controls remain in the session header.
jrcore-edgeAI Shutdown is isolated at the bottom-right; its label and
confirmation explicitly distinguish device poweroff from closing MicroVision.
The existing authorization and safe poweroff behavior are unchanged. Native vector icons require no extra packages.

- Wide windows use a resizable side-by-side live camera and face activity panel.
  Drag the splitter to choose a bigger camera or wider/auto-wrapping face grid.
  At narrow widths the layout stacks vertically. Face cards have independent
  scrolling, so the camera stays visible with many tracks.
- jrcore-edgeAI and desktop telemetry are one slim inline strip (wraps on narrow screens).
  Credentials disappear after successful pairing. Session paths/errors use
  a compact footer with full text in the tooltip and a folder shortcut.
- True fullscreen is aspect-fit without a permanent toolbar; Esc or the
  floating exit button returns. No image stretching or clipping.
- Standby/connection-loss video surface uses the separate supplied monochrome
  JR-CORE logo.webp (exact 1024 × 1017 original WebP bytes embedded in
  standby_brand.py, preserving transparency and aspect ratio). The original
  green taskbar/EXE icon is unchanged. Native text distinguishes waiting,
  establishing the connection, interrupted video/reconnecting, expired
  pairing authorization and explicit device shutdown. The three-dot
  activity animation updates only its small rectangle at 400 ms intervals
  while an actual connection/reconnect attempt is active, and stops when
  video is live or the view is hidden. Fullscreen shares the same state.
  No new dependency, network request or edge update is needed.
- The user-supplied logo is embedded as the original WebP bytes, converted to
  PNG once for Qt and padded without redrawing for a multi-resolution ICO.
  Window/taskbar icon and EXE icon use the same assets; run the build script
  again to apply the EXE icon. Windows taskbar behavior/packaging still needs
  native validation.
- The in-dashboard logo/title/version row has been removed. The supplied logo
  remains the window/taskbar/EXE icon. Connection, recording and power control
  share a compact toolbar. Camera and face panel behavior is unchanged.
- TX (amber) and RX (green) are boxed activity indicators that flash from
  actual HTTP request sends and response headers received on this desktop's
  connection, including pairing and recording. They are not hardware packet LEDs.
- NET TRAFFIC displays the combined measured eth0 transmit and receive
  bit rate on jrcore-edgeAI, using Kbps or Mbps automatically. Hover for
  directional rates from the device perspective. Rates are sampled once per
  second; Wi-Fi is excluded. Stale, unavailable, or mock samples display —.
  With the old engine, the rate is unavailable until it is updated. No new
  thread, network request or dependency is introduced. Rates also appear
  in the session telemetry CSV (blank if unavailable).
- Stop immediately disables Start/Stop and opens a non-blocking, window-modal
  saving dialog and finalization banner. They show buffered events remaining,
  source file finalization, CSV export and optional face crop export. An indeterminate activity bar
  and elapsed time avoid guessing an ETA or completion percentage. Segment
  and frame/event counts are reported where available. A persistent,
  dismissible success/warning/error banner and Open session folder action
  are shown when finished; saved source archives are distinguished from
  optional export failures. Start becomes available only when the recorder
  worker and all export workers have exited. MP4 rendering is a separate offline task.
- No camera/Hailo inference changes. The new recording profile drops all
  720p video archives and removes the native display JPEG writer.

## Architecture

- Pairing: six-digit PIN over private wired LAN; the returned bearer stays in
  process memory. Use a trusted direct Ethernet connection (HTTP is not TLS).
- Video receiver: bounded packet read, exact frame ID and sensor timestamp
  match, native Qt JPEG decoding, latest-only mailbox.
- Metadata receiver: system status at 1 Hz, motion grid at 5 Hz when enabled.
- Compositor: native QPainter on a background-owned QImage; batched line and
  point primitives. Heatmap is a small color raster scaled onto the image.
  No cross-frame landmarks; stale/future heatmaps and stale expression samples
  are suppressed. The GUI only presents the most recent completed composite.
- Face cards: 3 Hz (approximately), responsive grid, visible-region painting,
  current source-preview crops, per-track motion chart and expression bars.
  Temporary tracks and visual-category scores are experimental; do not use
  them to infer internal emotion, engagement or evaluate students.
- Recorder: shared jrcore-edgeAI recorder protocol and independent bounded
  source disk writer. All dataset files are on the laptop.
  A user must confirm recording consent; interval photos have separate consent.
  Default 5-minute segmentation. Stop freezes a server event cutoff, tries
  to drain buffered events for up to 15 seconds (plus bounded in-flight I/O),
  then finalizes; warnings are retained in session.json. No unbounded queues.
- Local metrics: actual presented-frame rate, compositor P95, process CPU
  normalized by host logical CPU count, and process RAM RSS (psutil).
  jrcore-edgeAI capture/AI, temperature and RAM remain separate.

## Raspberry Pi

jrcore-edgeAI Shutdown requires jrcore-edgeAI v0.6.1 or later. Update to v0.6.2
for source-only recording without redundant preview traffic. Update to
v0.6.5 for live Ethernet throughput and camera controls. Stop the old
engine with Ctrl+C (finish any recording first), then update the branch below.
If jrcore-edgeAI v0.6.5 is already running, the v0.1.9 desktop UI is
desktop-only: no device restart or update is required. The one-time root installer adds a fixed systemd
poweroff helper and exact sudoers command for the non-root engine account;
it does not start the helper, install an autostart unit, or power off the Pi.
Without the installer/opt-in flag, ordinary streaming and recording remain
compatible with v0.6.0, but jrcore-edgeAI Shutdown is unavailable.

```bash
cd ~/JRMicroVision-edge
git fetch origin
git switch desktop-v0.1.9
git pull --ff-only
cd edge
# Only if not installed previously:
# sudo bash install_safe_shutdown.sh
python3 main.py --ai mesh --mesh-overlap --mesh-workers 2 --cv-threads 1 \
  --detector-preprocess yuv --expression-experiment --expression-fps 3 \
  --recording-enabled --record-buffer-mib 128 --archive-fps 10 --safe-shutdown
```

Pi is still 10.77.0.2 on the direct Ethernet interface; laptop 10.77.0.1.
Copy the six-digit PIN from the terminal for this development test.
The Pi's raw archive is an unannotated 4K JPEG-derived stream, sampled at 10
FPS by default; capture and AI remain targeted at 15 FPS. With recording
inactive, the 4K encoder should remain idle.

### Camera settings (v0.1.9)

Pair normally and click Camera settings next to the live camera toolbar.
The dialog reads supported control ranges from the configured camera, not
hard-coded model specifications. Only the capture process calls Picamera2
set_controls; settings are sent as one allowlisted, authenticated request
when Apply is pressed. The stream and AI pipeline stay running; changes are
applied to the source, not a desktop-only colour filter. Unsupported controls
are hidden. Driver acceptance is acknowledged, and exposure/gain/colour
temperature readouts report sampled camera metadata, not guaranteed exact
effect of a control on the very next frame.

- Auto exposure, manual shutter (ms) and analogue gain (when supported).
- EV compensation in auto mode; optional 50/60 Hz anti-flicker in auto mode.
- Auto white balance or manual red/blue gains (when supported).
- Brightness, contrast, saturation and sharpness.
- Apply is temporary. Save as default applies the staged values and saves
  the startup calibration on the device, not the laptop. Reboot/restart
  reloads that profile; moving to another classroom only requires recalibration.
- Auto / defaults stages the camera defaults without deleting the profile.
  Restore defaults asks for confirmation, resets camera controls and removes
  the startup calibration. It never deletes research recordings.
- Manual shutter is bounded by both the camera control range and the fixed
  frame period minus 1 ms, so frame-duration configuration is never changed.
  Not every requested exposure is attainable; inspect actual metadata.
- Lens focus and aperture remain physical/manual on the HQ camera.
  Zoom/crop, sensor mode and resolution are intentionally not exposed.
- Camera edits are blocked while a recording lease is active, and recording
  and jrcore-edgeAI Shutdown are blocked while a camera command is pending.
  Wait for exposure and colour to settle before starting a session.
- Initial settings and sampled measured metadata are retained in session.json,
  telemetry events and data/camera_controls.csv, with observed source frame
  ID and sensor timestamp. Requested values for auto-managed fields are UI
  defaults/staged manual values, not measured values. Auto exposure/WB may
  continue changing during recording; use manual mode if stable observations
  are needed for a research protocol.

Mock tests drive the same HTTP endpoint and native dialog; IMX477 physical
controls (including anti-flicker availability), image quality and sustained
frame rate still require acceptance testing.

### jrcore-edgeAI Shutdown

The button is available only on a paired live connection to an opt-in
v0.6.1+ engine. It asks for explicit confirmation. If recording, Stop
drains and finalizes all selected laptop outputs, and an error/recording
warning cancels automatic poweroff. On the Pi, the authenticated endpoint
accepts only the direct Ethernet operator (10.77.0.1), rejects active
recording leases and blocks new starts once a shutdown request is reserved.
A fixed root-owned systemd service waits 15 seconds before asking systemd
to power off, allowing the engine's coordinated worker cleanup to start
first. "POWEROFF QUEUED" is an acknowledgement, not proof the Pi is off.
Wait until OS shutdown completes before removing physical power.
A request with an uncertain outcome is never retried automatically.
Disconnect/close/temporary network loss never powers off the Pi.
This is **not** an always-available controller: the engine must still be
running and paired. Autostart, start/stop/restart and OLED remain separate
future work. To remove the installed helper (only while no shutdown is
pending), remove /etc/sudoers.d/jrcore-poweroff and
/etc/systemd/system/jrcore-poweroff.service as root, then systemctl
daemon-reload; launch without --safe-shutdown.
Only the HTTP/service command logic was simulated in development, not
an actual poweroff on the physical Pi.

## Windows developer test (one time)

Use PowerShell in the existing repository clone:

```powershell
cd ~/JRMicroVision-edge
git fetch origin
git switch desktop-v0.1.9
git pull --ff-only
cd desktop
py -3 -m venv .venv-desktop
.\.venv-desktop\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-desktop\Scripts\python.exe app.py
```

PySide6 (Qt6) is the intended Windows binding. A PySide2/PyQt5 fallback is
for local development testing only. Enter the PIN and click Connect.
Toggle Pose / Face / Mesh / Motion heatmap. Start recording opens a compact
dialog for destination, segment length, selected outputs and consent.
Close during recording asks whether to finish first. Disconnecting does
not shut down the Raspberry Pi. If the Pi restarts, disconnect and pair
with the new PIN.

## Build the teacher-facing EXE

Run this on a Windows developer machine from desktop/:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1
```

The default output is dist/JRMicroVision/JRMicroVision.exe. Distribute the
**whole** JRMicroVision folder (Qt plugins and libraries are included).
To build a portable single-file EXE instead:

```powershell
powershell -ExecutionPolicy Bypass -File .\build_windows.ps1 -OneFile
```

This outputs dist/JRMicroVision.exe. The build checks bundled application
startup, Pillow and FFmpeg availability. FFmpeg is needed only for optional
post-session MP4 exports. No Git, Python, Pillow, browser or WebView runtime
is required for the end user of a correctly built and tested package.
The Windows beta release branch adds an Inno Setup per-user x64 installer.
From a Windows machine with Python 3.12 and Inno Setup 6 available, run
`powershell -ExecutionPolicy Bypass -File .\build_installer.ps1`.
The GitHub Actions workflow on `release/windows-v0.1.10` builds it, checks
the packaged and installed app startup and uninstall, and publishes a beta
release with a SHA-256 checksum only after those checks pass.
See https://github.com/jrcoreid-repo/JRMicroVision/releases for the installer.
The beta is unsigned. Actual target-laptop capture/recording tests,
antivirus compatibility and redistribution/license review before wider
deployment remain necessary. Exact build dependency versions and available
third-party notices are included.

## Session files

Default save path: ~/JRMicroVision_Records. New native-desktop sessions save:

- part_NNNN/clean_4k.mkv (original clean JPEG frames, not Bayer RAW),
  frames.csv (source IDs/timestamps/offsets) and events.jsonl.
- data/ time-series CSVs, including poses, face boxes, compressed facial
  landmarks, visual expression/motion, telemetry and sampled camera controls.
- analysis_results/part_NNNN/rendered_1080p.mp4, if requested via Analysis & Render
  (derived from the source and exact AI metadata, not a recording of the live window).
- face_samples/part_NNNN/*.jpg, index.csv and summary.json if separately
  consented. Enable "Save face crop dataset" in the Start dialog; default
  interval when enabled is 5 seconds. Crops are from exact matched source
  frames, minimum short side 64 source pixels, maximum saved edge 512 pixels
  without upscaling. Track IDs in the index are temporary session IDs,
  not identities. Exports run during recording on closed segments; Stop waits for the remaining work.
  The footer reports count and reason for zero crops; an empty summary
  does not imply there were no people in the scene.

No preview_720p.mkv, preview_frames.csv, rendered_720p.mp4 or native
display_preview.mkv is created by this native desktop profile. Older
sessions remain untouched. Live preview stays 720p. With edge-v0.6.2 the
server omits preview events from the recorder lease; on v0.6.0/1 the desktop
consumes and discards those events without writing preview files.
Default rotation is 5 minutes. Archive sampling is nominally 10 fps
independent of 15 fps capture/AI. All outputs stay on the laptop. Recording,
face crops and optional annotated MP4 should be used only for consented research.

## Validation so far

The local harness had Linux Qt5 (PySide2), not a Windows Qt6 runtime.
Use tests from the repository root (Linux):

```bash
PYTHONPATH=edge:desktop QT_QPA_PLATFORM=offscreen python3 -m unittest discover -s desktop/tests -v
PYTHONPATH=edge:desktop QT_QPA_PLATFORM=offscreen python3 desktop/tests/mock_integration.py
PYTHONPATH=edge:desktop QT_QPA_PLATFORM=offscreen python3 desktop/bench_render.py --iterations 60
```

Windows benchmark after installing developer dependencies:

```powershell
cd desktop
.\.venv-desktop\Scripts\python.exe bench_render.py --iterations 60
```

Synthetic 1280x720 compositing, 30 measured iterations after warm-up, one
local Qt5 run: 1 face 10.78 ms median / 15.72 ms P95; 8 faces 22.05 / 33.44;
30 faces 45.32 / 62.84. These are artificial landmark points, not actual
classroom detection and not simultaneous receive/decode/paint/record times.
Results vary with hardware and load; at 30 faces the 66.7 ms frame budget
has little headroom. The 30-face bench is not a claim that the current Pi
configuration performs 30 meshes per frame. Existing mesh budget remains.
Mock HTTP integration exercised PIN pairing, native JPEG display, motion
layer, source-only storage, Stop drain, CSV and TX/RX counters with synthetic
720p inputs (not physical 4K or Hailo testing). Synthetic exact-match face
crop and legacy preview discard tests also pass.

## Next work

- Benchmark on target Windows laptop with real Pi, compare idle vs recording.
- Measure 1, 3, 8, and larger consented subject counts; tune if needed.
- Separate persistent Pi systemd control service (start, stop, restart,
  safe reboot/poweroff while engine is offline) and autostart. The current
  poweroff-only helper is intentionally narrow.
- Choose installer and verify native Windows release; OLED hardware later.
