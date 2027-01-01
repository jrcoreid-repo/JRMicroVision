"""Camera and JPEG workers. Each process owns its native runtime."""
import io
import time
import numpy as np


def configure_opencv(threads=1):
    import cv2
    cv2.setNumThreads(threads)
    return cv2


def capture(cfg, stop, main, low, stats, camera_commands=None, camera_state=None):
    w, h = cfg.width, cfg.height
    lw, lh = cfg.preview_width, cfg.preview_height
    seq = 0
    from camera_control import CameraRuntime,CameraProfile,DEFAULT_PROFILE,capabilities,mock_capabilities,get_flicker_enums
    runtime=None
    if cfg.mock:
        if camera_commands is not None:
            caps=mock_capabilities(cfg.fps)
            profile=CameraProfile(cfg.camera_profile,dict(model="mock",width=w,height=h,fps=cfg.fps),caps) if getattr(cfg,"camera_profile",None) else None
            runtime=CameraRuntime(camera_commands,camera_state,caps,lambda _:None,True,{False:0,True:1},profile)
        # Deliberately synthetic luma pattern, no camera or private data.
        tick = time.monotonic()
        while not stop.is_set():
            start = time.monotonic()
            if runtime:runtime.poll()
            seq += 1
            ts = time.monotonic_ns()
            for slot, ww, hh in [(main, w, h), (low, lw, lh)]:
                image = np.full((hh*3//2, ww), 128, dtype=np.uint8)
                ramp=((np.arange(ww, dtype=np.uint32)[None,:] + seq*8) % 220 + 16).astype(np.int16)
                if runtime:ramp=np.clip(ramp+round(100*runtime.settings.get("brightness",0)),16,235)
                image[:hh] = ramp
                slot.put(seq, ts, image)
            if runtime:runtime.publish({"ExposureTime":runtime.settings.get("exposure_us"),"AnalogueGain":runtime.settings.get("gain"),"FrameDuration":round(1e6/cfg.fps)},seq,ts)
            stats.update(elapsed=time.monotonic()-start)
            tick += 1/cfg.fps
            stop.wait(max(0, tick-time.monotonic()))
        return

    from picamera2 import Picamera2
    with Picamera2() as camera:
        params = camera.create_video_configuration(
            main={"size": (w,h), "format": "YUV420"},
            lores={"size": (lw,lh), "format": "YUV420"},
            sensor={"output_size": (4056,2160), "bit_depth": 10},
            controls={"FrameDurationLimits": (round(1e6/cfg.fps),)*2},
            buffer_count=4, queue=False)
        camera.configure(params)
        for name, ww, hh in [("main",w,h),("lores",lw,lh)]:
            stream = camera.stream_configuration(name)
            if tuple(stream["size"]) != (ww,hh) or stream["stride"] != ww:
                raise RuntimeError(f"Unsupported {name} geometry/stride: {stream}")
        camera.start()
        try:
            enums=get_flicker_enums()
            caps=capabilities(camera.camera_controls,cfg.fps,enums)
            profile=CameraProfile(getattr(cfg,"camera_profile",None) or DEFAULT_PROFILE,
                dict(model=str(camera.camera_properties.get("Model","unknown")),width=w,height=h,fps=cfg.fps),caps)
            runtime=CameraRuntime(camera_commands,camera_state,caps,camera.set_controls,False,enums,profile)
            while not stop.is_set():
                start = time.monotonic()
                if runtime:runtime.poll()
                request = camera.capture_request()
                try:
                    metadata=request.get_metadata()
                    ts = int(metadata.get("SensorTimestamp", time.monotonic_ns()))
                    seq += 1
                    # One request, both streams share the same frame ID.
                    for name, slot, ww, hh in [("main",main,w,h),("lores",low,lw,lh)]:
                        arr = request.make_array(name)
                        if arr.shape != (hh*3//2,ww):
                            raise RuntimeError(f"{name}: unexpected YUV shape {arr.shape}")
                        slot.put(seq, ts, np.ascontiguousarray(arr))
                finally:
                    request.release()
                if runtime:runtime.publish(metadata,seq,ts)
                stats.update(elapsed=time.monotonic()-start)
        finally:
            camera.stop()


def i420_planes(payload,w,h):
    flat=np.frombuffer(payload,np.uint8)
    n=w*h;q=n//4
    if flat.size!=n+2*q:raise ValueError("Invalid I420 size")
    return flat[:n].reshape(h,w),flat[n:n+q].reshape(h//2,w//2),flat[n+q:].reshape(h//2,w//2)

def encode(cfg, stop, source, target, stats, preview=False, gate=None):
    w,h = (cfg.preview_width,cfg.preview_height) if preview else (cfg.width,cfg.height)
    quality = cfg.preview_quality if preview else cfg.quality
    direct=None
    if not cfg.mock and not preview and cfg.archive_jpeg_backend=="yuv":
        import simplejpeg
        direct=simplejpeg.encode_jpeg_yuv_planes
    cv2 = None if cfg.mock or direct else configure_opencv(cfg.cv_threads)
    last = 0;next_due=0.;first=True
    fps=cfg.fps if preview else cfg.archive_fps
    while not stop.is_set():
        if gate is not None and not gate.is_set():
            stats.touch();first=True;next_due=0.
            stop.wait(.05);continue
        now=time.monotonic()
        if not preview and fps<cfg.fps and now<next_due:
            stats.touch();stop.wait(min(.02,next_due-now));continue
        frame = source.get(last)
        if frame is None:
            stop.wait(.005)
            continue
        seq,ts,payload = frame
        start = time.monotonic()
        if direct is not None:
            jpeg=direct(*i420_planes(payload,w,h),quality=quality)
        elif cv2 is None:
            from PIL import Image
            out = io.BytesIO()
            Image.frombytes("L",(w,h),payload[:w*h]).save(out,"JPEG",quality=quality)
            jpeg = out.getvalue()
        else:
            # Native conversion and JPEG encoding; no Python pixel loop.
            yuv = np.frombuffer(payload,np.uint8).reshape(h*3//2,w)
            bgr = cv2.cvtColor(yuv,cv2.COLOR_YUV2BGR_I420)
            ok, encoded = cv2.imencode(".jpg",bgr,[cv2.IMWRITE_JPEG_QUALITY,quality])
            if not ok:
                raise RuntimeError("JPEG encode failed")
            jpeg = encoded.tobytes()
        if gate is not None and not gate.is_set():continue
        target.put(seq,ts,jpeg)
        stats.update(skipped=0 if first else max(0,seq-last-1),elapsed=time.monotonic()-start,size=len(jpeg))
        first=False;last=seq
        if not preview and fps<cfg.fps:
            next_due=max(next_due+1/fps,start) if next_due else start+1/fps


def motion(cfg,stop,source,target,stats):
    """Image-space luma change, NOT emotion, physical velocity, or engagement."""
    from shared import encode_json
    w,h=cfg.preview_width,cfg.preview_height
    last=0; previous=None; previous_ts=0; smooth=None
    while not stop.is_set():
        frame=source.get(last)
        if frame is None: stop.wait(.01); continue
        seq,ts,payload=frame
        start=time.monotonic()
        luma=np.frombuffer(payload,np.uint8,count=w*h).reshape(h,w)
        # Fixed 32 x 18 grid, ignore tiny remainder at the edges.
        bh,bw=h//18,w//32
        luma=luma[:18*bh,:32*bw].astype(np.int16)
        if previous is not None and 0<ts-previous_ts<1_000_000_000:
            changed=np.abs(luma-previous)>=cfg.motion_threshold
            grid=changed.reshape(18,bh,32,bw).mean(axis=(1,3))
            smooth=grid if smooth is None else .7*smooth+.3*grid
            target.put(seq,ts,encode_json(dict(frame_id=seq,grid=smooth.round(4).tolist(),
                          changed_fraction=round(float(changed.mean()),4),
                          interval_ms=round((ts-previous_ts)/1e6,2))))
        else:
            smooth=None
            target.put(seq,ts,encode_json(dict(frame_id=seq,grid=None,changed_fraction=None)))
        previous=luma; previous_ts=ts
        stats.update(skipped=max(0,seq-last-1),elapsed=time.monotonic()-start)
        last=seq
        stop.wait(max(0,1/cfg.motion_fps-(time.monotonic()-start)))
