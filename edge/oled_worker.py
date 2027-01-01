"""Optional low-rate, isolated status display; never touches the camera."""
import json
import time

def oled_worker(cfg,stop,status,stats):
    display=None
    if cfg.oled!="mock":
        try:
            from luma.core.interface.serial import i2c
            from luma.oled.device import ssd1306,sh1106
            from PIL import Image,ImageDraw,ImageFont
            display={"ssd1306":ssd1306,"sh1106":sh1106}[cfg.oled](i2c(port=cfg.oled_bus,address=cfg.oled_address),width=128,height=64)
            font=ImageFont.load_default()
        except Exception as exc:
            print("OLED unavailable:",exc,flush=True)
    seq=0;data={};previous=None
    def fmt(key):
        v=data.get(key)
        return f"{v:.1f}" if isinstance(v,(int,float)) else "--"
    while not stop.is_set():
        start=time.monotonic()
        item=status.get(seq)
        if item:seq=item[0];data=json.loads(item[2])
        lines=["JR-CORE MicroVision",f"PIN: {cfg.record_pin or '------'}",cfg.host,
               f"Cam {fmt('capture')} AI {fmt('ai')}",f"CPU {fmt('temp')} C", "REC ACTIVE" if data.get("recording") else "LIVE / IDLE"]
        if cfg.oled=="mock" and lines!=previous:print("OLED | "+" | ".join(lines),flush=True)
        if display is not None:
            try:
                im=Image.new("1",(128,64));draw=ImageDraw.Draw(im)
                for i,line in enumerate(lines):draw.text((0,i*10),line,font=font,fill=255)
                display.display(im)
            except Exception as exc:
                print("OLED stopped:",exc,flush=True);display=None
        previous=lines;stats.update(elapsed=time.monotonic()-start)
        stop.wait(1)
