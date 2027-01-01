"""Optional low-rate, isolated status display; never touches the camera."""
import json
import time


def oled_worker(cfg,stop,status,stats):
    display=None
    if cfg.oled!="mock":
        try:
            from luma.core.interface.serial import i2c
            from luma.oled.device import ssd1306,sh1106
            from oled_ui import screen,choose_page
            display={"ssd1306":ssd1306,"sh1106":sh1106}[cfg.oled](
                i2c(port=cfg.oled_bus,address=cfg.oled_address),width=128,height=64)
            display.display(screen("boot",cfg.record_pin,cfg.host))
        except Exception as exc:
            print("OLED unavailable:",exc,flush=True)
            display=None
    seq=0;data={};previous=None;last_status=None
    page_start=time.monotonic();previous_recording=None;previous_image=None
    def fmt(key):
        v=data.get(key)
        return f"{v:.1f}" if isinstance(v,(int,float)) else "--"
    while not stop.is_set():
        start=time.monotonic()
        item=status.get(seq)
        if item:
            try:
                received=json.loads(item[2])
                if not isinstance(received,dict):raise ValueError("status not an object")
                seq=item[0];data=received;last_status=start
            except (ValueError,TypeError):
                seq=item[0]
        fresh=last_status is not None and start-last_status<=4.
        recording=bool(data.get("recording")) if fresh else False
        if recording!=previous_recording:
            previous_recording=recording;page_start=start
        lines=["jrcore-edgeAI",f"PIN: {cfg.record_pin or '------'}",cfg.host,
               f"Cam {fmt('capture')} AI {fmt('ai')}",f"CPU {fmt('temp')} C",
               "REC ACTIVE" if recording else "LIVE / IDLE" if fresh else "WAITING / STATUS LOST"]
        if cfg.oled=="mock" and lines!=previous:
            print("OLED | "+" | ".join(lines),flush=True)
        if display is not None:
            try:
                page=choose_page(start-page_start,fresh,data,last_status is not None)
                frame=screen(page,cfg.record_pin,cfg.host,data if fresh else {})
                current=frame.tobytes()
                # Static PIN/boot frames need no repeated I2C transfer.
                if current!=previous_image:
                    display.display(frame)
                    previous_image=current
            except Exception as exc:
                print("OLED stopped:",exc,flush=True);display=None
        previous=lines;stats.update(elapsed=time.monotonic()-start)
        stop.wait(1)
    if display is not None:
        try:
            display.display(screen("stop",cfg.record_pin,cfg.host))
        except Exception as exc:
            print("OLED final screen unavailable:",exc,flush=True)
