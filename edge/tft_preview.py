#!/usr/bin/env python3
"""JR-CORE ILI9341 design prototype: mock data only, no engine integration."""
import argparse
import glob
import math
import struct
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageOps

W,H=320,240
BG="#0a1118"; PANEL="#14212b"; LINE="#263744"; FG="#edf4f6"
MUTED="#a0b2bd"; GREEN="#9bd94f"; TEAL="#51d4c2"; AMBER="#f4ba58"; RED="#f17872"
REGIONS=((0,0,320,34),(0,34,320,94),(0,94,320,158),(0,158,320,191),(0,191,320,240))
FONT_DIR=Path("/usr/share/fonts/truetype/dejavu")

@lru_cache(maxsize=32)
def font(size,bold=False,mono=False):
    name=("DejaVuSansMono" if mono else "DejaVuSans")+("-Bold" if bold else "")+".ttf"
    return ImageFont.truetype(str(FONT_DIR/name),size)

def text(d,xy,s,size=11,color=FG,bold=False,mono=False,anchor=None):
    d.text(xy,str(s),font=font(size,bold,mono),fill=color,anchor=anchor)

def panel(d,b):
    d.rounded_rectangle(b,radius=6,fill=PANEL,outline=LINE)

def bar(d,x,y,w,value,color):
    d.rounded_rectangle((x,y,x+w,y+3),2,fill=LINE)
    n=round(w*min(1,max(0,value)))
    if n:d.rounded_rectangle((x,y,x+n,y+3),2,fill=color)

def load_logo(path):
    if not path:return None
    with Image.open(path) as src:
        return ImageOps.contain(src.convert("RGBA"),(160,96),Image.Resampling.LANCZOS)

def boot(progress,logo=None):
    im=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(im)
    p=min(1,max(0,progress))
    if logo is not None:
        scale=.76+.24*p
        pic=logo.resize((max(1,round(logo.width*scale)),max(1,round(logo.height*scale))),Image.Resampling.LANCZOS)
        alpha=pic.getchannel("A").point(lambda a:round(a*min(1,p*2)))
        im.paste(pic,((W-pic.width)//2,34+(96-pic.height)//2),alpha)
        text(d,(160,145),"jrcore-edgeAI",18,FG,True,anchor="mm")
    else:
        text(d,(160,79),"JR-CORE",32,GREEN,True,anchor="mm")
        text(d,(160,114),"LABORATORY",11,MUTED,True,anchor="mm")
        text(d,(160,145),"jrcore-edgeAI",18,FG,True,anchor="mm")
    d.line((88,173,232,173),fill=LINE,width=1)
    bar(d,60,197,200,p,GREEN)
    text(d,(160,214),"DISPLAY TEST",10,MUTED,True,anchor="mm")
    return im

def dashboard(elapsed=0,logo=None):
    # All values below are deliberately simulated.
    im=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(im)
    if logo:
        icon=ImageOps.contain(logo,(23,23));im.paste(icon,(8,5+(23-icon.height)//2),icon)
    else:
        d.rounded_rectangle((8,10,14,25),2,fill=GREEN)
    text(d,(37 if logo else 20,7),"jrcore-edgeAI",15,FG,True)
    text(d,(313,9),"DEMO",10,AMBER,True,anchor="ra")
    d.line((8,32,312,32),fill=LINE)

    panel(d,(8,38,208,89))
    text(d,(16,43),"PAIRING PIN",9,MUTED,True)
    text(d,(16,55),"482 619",27,FG,True,True)
    panel(d,(214,38,312,89))
    d.ellipse((223,47,230,54),fill=TEAL)
    text(d,(235,44),"LAN LINK",9,TEAL,True)
    text(d,(223,59),"10.77.0.2",11,FG,True,True)
    text(d,(223,74),"1 Gbps",9,MUTED)

    ai=14.9 if int(elapsed)%9 else 14.0
    cpu=24+round(3*math.sin(elapsed*.7));temp=42.5+round(.4*math.sin(elapsed*.2),1)
    for x,label,value,unit,c in [(8,"CAPTURE","15.0","fps",GREEN),(111,"AI ENGINE",f"{ai:.1f}","fps",GREEN),(214,"CPU TEMP",f"{temp:.1f}","°C",TEAL)]:
        panel(d,(x,95,x+98,152))
        text(d,(x+8,101),label,9,MUTED,True)
        text(d,(x+8,114),value,23,c,True)
        text(d,(x+90,139),unit,9,MUTED,anchor="ra")

    text(d,(9,161),f"CPU {cpu:02d}%",10,FG,True)
    bar(d,9,177,83,cpu/100,TEAL)
    text(d,(107,161),"RAM 1.1 / 16 GB",10,FG,True)
    bar(d,107,177,91,1.1/16,GREEN)
    text(d,(216,158),"TX",9,TEAL,True)
    text(d,(311,158),f"{24+math.sin(elapsed)*2:.1f} Mb/s",10,FG,False,True,"ra")
    text(d,(216,173),"RX",9,MUTED,True)
    text(d,(311,173),"0.08 Mb/s",10,FG,False,True,"ra")

    d.line((8,190,312,190),fill=LINE)
    text(d,(9,196),"AUDIO",9,MUTED,True)
    level=10+int(4*math.sin(elapsed*3))
    for i in range(18):
        x=57+i*9
        c=(GREEN if i<12 else AMBER if i<16 else RED) if i<level else LINE
        d.rounded_rectangle((x,198,x+6,207),1,fill=c)
    text(d,(312,196),"-18 dB",10,FG,False,True,"ra")
    d.rounded_rectangle((8,215,84,234),4,fill="#312225")
    d.ellipse((15,222,21,228),fill=RED)
    text(d,(27,218),"REC",10,RED,True)
    seconds=int(elapsed)+1480
    text(d,(94,218),f"{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}",12,FG,True,True)
    text(d,(312,220),"4K  /  HAILO-8",10,MUTED,True,anchor="ra")
    return im

class TFT:
    def __enter__(self):
        import gpiod
        import spidev
        from gpiod.line import Direction,Value
        self.Value=Value
        for path in glob.glob("/dev/gpiochip*"):
            with gpiod.Chip(path) as chip:
                if "rp1" in chip.get_info().label.lower():
                    self.chip=path;break
        else:raise RuntimeError("RP1 GPIO controller not found")
        self.lines=gpiod.request_lines(self.chip,consumer="jrcore-tft-preview",config={
            24:gpiod.LineSettings(direction=Direction.OUTPUT,output_value=Value.ACTIVE),
            25:gpiod.LineSettings(direction=Direction.OUTPUT,output_value=Value.INACTIVE)})
        try:
            self.spi=spidev.SpiDev();self.spi.open(0,0);self.spi.max_speed_hz=10_000_000;self.spi.mode=0
            for val,delay in [(Value.ACTIVE,.05),(Value.INACTIVE,.05),(Value.ACTIVE,.15)]:
                self.lines.set_value(24,val);time.sleep(delay)
            self.cmd(0x01);time.sleep(.15);self.cmd(0x28)
            for c,v in [(0xc0,[0x23]),(0xc1,[0x10]),(0xc5,[0x3e,0x28]),(0xc7,[0x86]),(0x36,[0x28]),(0x3a,[0x55]),(0xb1,[0,0x18])]:self.cmd(c,v)
            self.cmd(0x11);time.sleep(.15);self.cmd(0x29);time.sleep(.1)
            return self
        except BaseException:
            self.__exit__(None,None,None);raise
    def __exit__(self,*_):
        try:
            if hasattr(self,"spi"):self.spi.close()
        finally:self.lines.release()
    def cmd(self,c,data=None):
        self.lines.set_value(25,self.Value.INACTIVE);self.spi.writebytes([c])
        if data is not None:
            self.lines.set_value(25,self.Value.ACTIVE);self.spi.writebytes2(bytearray(data))
    def push(self,im,box):
        x,y,r,b=box
        a=np.asarray(im.crop(box),dtype=np.uint16)
        rgb=((a[:,:,0]>>3)<<11)|((a[:,:,1]>>2)<<5)|(a[:,:,2]>>3)
        self.cmd(0x2a,struct.pack(">HH",x,r-1));self.cmd(0x2b,struct.pack(">HH",y,b-1));self.cmd(0x2c)
        self.lines.set_value(25,self.Value.ACTIVE);self.spi.writebytes2(bytearray(rgb.astype(">u2").tobytes()))
    def update(self,im,previous):
        if previous is None:
            self.push(im,(0,0,W,H));return W*H*2
        changed=ImageChops.difference(im,previous)
        total=0
        for x,y,r,b in REGIONS:
            dirty=changed.crop((x,y,r,b)).getbbox()
            if dirty:
                a,c,e,f=dirty
                self.push(im,(x+a,y+c,x+e,y+f));total+=(e-a)*(f-c)*2
        return total

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--logo",type=Path,help="Optional transparent PNG logo")
    p.add_argument("--preview-only",type=Path,help="Save dashboard PNG without hardware; also saves boot PNG")
    args=p.parse_args();logo=load_logo(args.logo)
    if args.preview_only:
        dashboard(6,logo).save(args.preview_only)
        boot(1,logo).save(args.preview_only.with_name(args.preview_only.stem+"_boot.png"))
        return
    with TFT() as display:
        prev=None
        for step in range(1,13):
            im=boot(step/12,logo);display.update(im,prev);prev=im
            time.sleep(.055)
        time.sleep(.35)
        start=time.monotonic();prev=None
        while True:
            now=time.monotonic();im=dashboard(now-start,logo)
            n=display.update(im,prev);prev=im
            print(f"DEMO | SPI payload {n:,} bytes | draw+transfer {(time.monotonic()-now)*1000:.1f} ms",flush=True)
            time.sleep(max(0,.5-(time.monotonic()-now)))

if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:print("\nDisplay preview stopped.")
