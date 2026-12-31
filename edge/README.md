# JR-CORE MicroVision — Edge v0.2

Experimental Raspberry Pi 5 + Hailo-8 pipeline for the RIIM research instrument.
Separate from the GPU/Runpod prototype at the repository root.

## What runs where

```
IMX477 + PiSP / Picamera2 (one camera process)
    | synchronized request: frame ID, sensor timestamp
    +-- 3840x2160 YUV420 slot --> JPEG archive process --+
    +-- 1280x720 YUV420 slot --> JPEG preview process --+--> bounded HTTP --> laptop
                              --> Hailo process -------+    clean JPEG + metadata
                                  YOLOv8s pose + SCRFD |    Canvas2D overlay
                              --> motion process ------+    local archive client
```

- Five independent processes with AI off; six with AI on; a supervisor joins and monitors them.
- **Latest-only**, fixed-capacity shared-memory slots (one writer, multiple readers), with short synchronized copies, no queue of full frames, and skip counters. Not zero-copy. The full-resolution stream is unannotated; 720p preview and inference share the same camera request. Network retains at most 24 previews and 24 results, pairing exact frame IDs only. No overlay if there is no recent matching pair.
- The OS schedules processes across the four CPU cores. OpenCV and common numerical thread pools default to one thread per process. This limits oversubscription but does not guarantee equal CPU load; native camera/Hailo/HTTP workers may have their own threads.
- One Hailo VDevice with round-robin model scheduling, not independent competing Hailo instances. Models use 640×640 letterboxed data; class scores, DFL/NMS, keypoints, resize, and serialization are CPU post-processing. SCRFD returns five facial landmarks, not dense facial landmarks or emotions. Decoder geometry assumes the exact bundled HEF tensor contracts.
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

If slow, try `--ai-fps 10`; capture stays at 15. Compare FPS, skipped frames, stage time, thermal status, RAM and per-core utilization. Do not turn every stage into multiple threads simply to raise CPU usage. With real classroom scenes, small/crowded faces may be missed because full-frame 640×640 inference discards detail. A future release should implement overlapping source-resolution tiles and cross-tile duplicate suppression, then evaluate recall against labeled consented data. No identity recognition, persistent person tracking, emotion, dense facial landmarks or micro-expression classification in this baseline.

### Phase 3 — laptop archive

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
The mock only checks IPC, network, JPEG and motion plumbing. Unit tests cover shared slots, exact-ID synchronization, NMS and synthetic HEF-shaped decoders. No camera, real HEF execution or Pi thermal/throughput has been tested in the development environment.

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
- HailoRT Python bindings: https://github.com/hailo-ai/hailort
- Reference decoder mathematics for the model families: https://github.com/hailo-ai/hailo-apps/blob/main/hailo_apps/postprocess/cpp/yolov8pose_postprocess.cpp and https://github.com/hailo-ai/hailo_model_zoo/blob/master/hailo_model_zoo/core/postprocessing/face_detection/scrfd.py
