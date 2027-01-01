# JR-CORE MicroVision — A/V acquisition integrity design
Status: proposed architecture, not implemented or hardware validated. Companion to desktop v0.2.0-dev.

## Scope
Capture the IMX477 archive and an optional consented USB microphone as research data, with no audio AI, FFT, speech recognition, compression, or persistent media storage on jrcore-edgeAI. The existing lightweight desktop waveform and dBFS meter are monitoring only. Keep the original clean video and PCM WAV unmodified; generate annotated audio/video later on the laptop. Use the existing authenticated direct Cat6 link. Preserve compatibility with video-only sessions.

## Existing state and why it needs changes
- The camera currently reads Picamera2 SensorTimestamp, falling back to time.monotonic_ns() in workers.py. A fallback must never be treated as an equivalent hardware timestamp without recording its origin and uncertainty.
- RecordHistory has bounded memory, a run_id, event_id, per-kind source sequence, and publication monotonic timestamp. record_session.py currently selects five-minute parts using publication time. Late JPEG/AI results can cross a publication-time boundary. It also freezes the latest published event at Stop, not the last captured sample.
- record_protocol.py does not accept audio yet. The desktop UI has a passive waveform/meter; its offline renderer supports a timestamped sidecar WAV, but has no live audio receiver, sample writer, drift correction or hardware-validated A/V synchronization.

## Common timebase
Choose Linux CLOCK_BOOTTIME nanoseconds as the device session timeline, after verifying the installed camera and audio driver timestamp semantics on the target Pi. Picamera2 describes SensorTimestamp as sensor readout timing in ns since boot; record the exposure interval as well if available. Do not subtract exposure or correct rolling shutter blindly. ALSA can report audio tracking timestamps and accuracy when the device/driver supports them; USB audio hardware/link timestamps may be estimated. Preflight must identify actual support, clock domain, driver, device, sample rate/channels/format and timestamp mode.

All components use the same run_id and a Pi-issued session_id. Define T0 and Tstop at the Pi, never by laptop packet arrival time. Capture timestamps remain 64-bit integer ns. Preserve original camera and audio source-clock timestamps separately. If a different monotonic clock is used by ALSA, measure and continuously verify mapping to BOOTTIME (bracket clock reads and retain uncertainty). A missing hardware timestamp is explicitly marked estimated/fallback, not silently promoted to verified. Suspend/reboot/clock discontinuity begins a new epoch or ends acquisition with a warning. Wall-clock UTC is metadata only.

PCM capture needs sample_index and sample_count as well as a timestamp. Sample clock may drift relative to Pi time. Periodically produce trusted anchor pairs (sample index, first-sample time on common timeline, uncertainty). Use ALSA status delay/available frames with precisely defined semantics to derive first-sample time; do not simply stamp the end of read(). Fit an affine or bounded piecewise mapping, retain raw anchors, estimated drift ppm and residuals. Split epochs on XRUN, timestamp discontinuity or device reattach. No interpolation across missing samples. Example: 100 ppm over one hour is 360 ms. The original WAV is never stretched or overwritten; only the offline rendered MP4 can be resampled/trimmed/padded according to the measured mapping.

References:
- Raspberry Pi Picamera2 manual, SensorTimestamp and capturing requests at specific times: https://pip-assets.raspberrypi.com/categories/652-raspberry-pi-camera-module-2/documents/RP-008156-DS-8-picamera2-manual.pdf
- Linux ALSA PCM timestamping: https://docs.kernel.org/sound/designs/timestamping.html

## Edge acquisition and transport
- Use a dedicated AudioCapture worker (ALSA native/hw capture if negotiated format supports it) alongside camera, Hailo, preview/archive and network workers. Do not block camera capture on audio or disk. No real-time priority/core pinning until measured. Nominal PCM S16_LE 48 kHz mono; negotiate and log the actual supported format without invisible resampling. Capture and pack ~100 ms blocks (4800 samples = 9600 bytes at nominal mono rate); ALSA periods can be shorter if needed, coalesce blocks independently. Approx. 0.768 Mbit/s PCM payload, 28.8 MB/5 min and 345.6 MB/hour. Audio optional and off by default unless explicitly consented; preflight/monitoring must be visibly enabled.
- Recommend independent audio and video/metadata retained histories and cursors over authenticated TCP, so variable video frame size or evictions cannot evict audio blocks, and slow audio cannot block video. Existing recording history remains the video/metadata lane. A separate audio ring with e.g. 16 MiB byte cap plus event cap is a proposed starting point (~2–3 minutes at nominal PCM depending on overhead); tune after measuring. Existing archive history 128 MiB at ~69 Mbit/s would hold only ~15 seconds before overhead; 256 MiB roughly 30 seconds, not a zero-loss guarantee. Tune using measured worst-case total bytes/s, history age and event population, not RAM size alone.
- Each lane carries run/session identifier and strict sequence. Receiver requests from the last durable cursor after disconnect, detects duplicate, out-of-order, expired history and source epoch changes. Version negotiation rejects incompatible formats; old clients must not silently record an incomplete audio-enabled session. Validate length and optional end-to-end CRC32 for each audio payload and source video payload; check sample_count * channels * bytes_per_sample == payload bytes. Record validation/counter results. TCP alone is not a completeness guarantee across disconnects or producer drops.
- Send data immediately; retain only bounded temporary buffers. Per-lane counters include produced, published, evicted, acknowledged, dropped, XRUN, sample gap, last timestamp, queue high-water and disk-lag (acknowledgement advances only after the chosen disk commit boundary). Expose ring retention seconds and free disk reserve. Avoid blocking capture in retry paths. On exhaustion, mark loss rather than faking samples; if complete recording is required, stop with explicit incomplete status or require user decision. No unlimited buffering or Pi media files.

### Proposed audio block envelope (illustrative fields, not released wire format)
```json
{
  "schema": 3, "kind": "audio", "run_id": "...", "session_id": "...",
  "sequence": 123, "audio_epoch": 1,
  "first_sample_index": 590400, "sample_count": 4800,
  "capture_start_ns": 123456789000, "clock": "CLOCK_BOOTTIME",
  "source_timestamp_ns": 123456789000, "timestamp_origin": "alsa_status_estimate",
  "timestamp_uncertainty_ns": null,
  "sample_rate": 48000, "channels": 1, "format": "S16_LE",
  "payload_bytes": 9600, "crc32": "..."
}
```
Nanosecond units do not imply nanosecond accuracy. Unknown uncertainty remains null; such timestamps are not classified as verified.

## Session boundaries, storage and recovery
- The Pi establishes a single start time T0 and cutoff Tstop for both lanes. Audio is trimmed at the sample boundary; include source frames with capture time in [T0,Tstop). Worker completion/watermark acknowledges all eligible events or declares missing. Stop drains outstanding pre-cutoff data even if published later. No pre-start or post-stop capture in the project. Bounded timeout produces explicit incomplete status rather than an infinite wait. Keep existing source sequence/gap and lease checks.
- Use part boundaries T0 + n*300 seconds, not publication or reception time. Split PCM sample blocks against measured time mapping at boundaries; record exact sample offsets. Each segment stores its own camera first/last timestamp, audio sample range, gap log and sync metadata. Delayed AI remains keyed to exact original frame ID and timestamps; route late metadata into a session-level ledger if the part is already closed, consolidate on laptop. Ensure bounded open segment count; never silently drop delayed observations at segment boundaries.
- Write clean 4K MKV, frame index, PCM WAV, audio_blocks.csv and sync_anchors.csv incrementally on laptop. Keep original bytes and format unchanged; if audio has gaps, retain separate contiguous WAV spans or an explicitly documented recoverable raw/index representation; never pretend gaps are genuine silence. If convenient rendered media needs silence for gaps, label those intervals in the report and make the fill only in derived output. Existing simple audio.wav + audio.json contract is suitable only for contiguous, clock-mapped segments; extend the offline renderer before accepting drift/gap sessions. Record per-part byte counts, committed ranges, checksums, gap details and warnings in atomic session manifest. Recover interrupted segments without overwriting originals. Complete is allowed only when every selected stream is accounted for; distinguish complete-with-warnings from complete-with-no-detected-loss.
- Current source capture ~15 Hz, default archive ~10 Hz. Intentional archive sampling is not frame loss. Track capture, selected, encoded, received, committed and dropped independently. Do not report all 15 capture frames archived if only 10 Hz archive enabled.

## Validation gates before field deployment
1. Device preflight: enumerate USB audio, negotiated format, ALSA timestamp capabilities, timestamp origin/accuracy, camera clock, sample continuity, exposure metadata; check silence/clipping/USB disconnect. Validate 1 and 5 minute recording with real microphone and camera.
2. Lab A/V calibration: simultaneous physical LED/visible flash and click from a common stimulus at start/end and periodically. Estimate offset/drift on the actual sensor and microphone, including physical/acoustic path delay and shutter/readout. Capture a high-frame-rate calibration mode or independent reference for sub-frame timing claims; 15 Hz capture has ~66.7 ms frame spacing and 10 Hz archive ~100 ms, so 20 ms alignment cannot be independently established from ordinary sparse video alone.
3. Sustained 60-minute capture with recording, live preview, pose, face, mesh and expression workers enabled: capture vs selected vs stored frame rates, sample count/duration, lost blocks/XRUN, packet/CRC/sequence gaps, A/V offset and drift residual (median/P95/max), CPU per-core, RAM, temperature, throttling, Ethernet and disk. Proposed targets: zero unexpected audio sample gaps, zero lost selected video frames, no unexplained timestamp discontinuity; measured alignment within one archived frame, with aspirational <=20 ms residual only when validated by a suitable reference. Record achieved results, not presumed accuracy. Do not demand 15 fps archive unless configured and benchmarked.
4. Fault tests: 1–10 s link interruption within retention, then longer-than-retention, unplug/replug USB microphone, storage full, corrupt/truncated packet, restart, Stop during pending capture. Recovered ranges must be deduplicated; unrecovered data must be visible as gaps/warnings, not silently labelled success.
5. Repeat with multiple faces and real classroom lighting/load. Confirm audio does not meaningfully worsen sustained selected archive FPS, preview latency or system stability relative to same configuration without audio. Verify no throttling and no kernel warnings.

## Implementation order
A. Preflight and timestamp diagnostics on Pi (nonrecording test).
B. Independent PCM worker, bounded ring, protocol/cursor contracts and synthetic failure tests.
C. Windows receive/write WAV + index/anchors, display waveform/level using latest bounded snapshot, finalize across shared capture-time boundaries. No live audio analysis. Consent and enabled status visible.
D. Upgrade offline A/V rendering to use anchor-based mapping, preserve source, make sync/gap report and add calibration controls if needed.
E. Real microphone calibration, stress and fault validation before building Windows installer or enabling automatic production startup.
