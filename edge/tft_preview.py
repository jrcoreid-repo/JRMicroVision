#!/usr/bin/env python3
"""Shared ILI9341 dashboard renderer and standalone demo."""
import argparse
import base64
import io
import glob
import math
import struct
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageChops, ImageOps

W,H=320,240
BG="#f6f8f7"; PANEL="#ffffff"; LINE="#d7e0dc"; FG="#17302e"
MUTED="#5d706c"; GREEN="#6ba500"; TEAL="#148477"; AMBER="#b87c12"; RED="#bd4948"
REGIONS=((0,0,320,34),(0,34,320,94),(0,94,320,158),(0,158,320,191),(0,191,320,240))
FONT_DIR=Path("/usr/share/fonts/truetype/dejavu")

@lru_cache(maxsize=32)
def font(size,bold=False,mono=False):
    name=("DejaVuSansMono" if mono else "DejaVuSans")+("-Bold" if bold else "")+".ttf"
    return ImageFont.truetype(str(FONT_DIR/name),size)

def text(d,xy,s,size=11,color=FG,bold=False,mono=False,anchor=None):
    d.text(xy,str(s),font=font(size,bold,mono),fill=color,anchor=anchor)

def panel(d,b,fill=PANEL,outline=LINE):
    d.rounded_rectangle(b,radius=6,fill=fill,outline=outline)

def bar(d,x,y,w,value,color):
    d.rounded_rectangle((x,y,x+w,y+3),2,fill=LINE)
    n=round(w*min(1,max(0,value)))
    if n:d.rounded_rectangle((x,y,x+n,y+3),2,fill=color)

def load_logo(path=None):
    if path:
        with Image.open(path) as src:
            return ImageOps.contain(src.convert("RGBA"),(128,128),Image.Resampling.LANCZOS)
    from tft_logo import LOGO_PNG_B64
    with Image.open(io.BytesIO(base64.b64decode(LOGO_PNG_B64))) as src:
        return src.convert("RGBA")

def paste_logo(im,logo,x,y,size,opacity=1):
    pic=ImageOps.contain(logo,(size,size),Image.Resampling.LANCZOS)
    alpha=pic.getchannel("A").point(lambda a:round(a*opacity))
    im.paste(pic,(x+(size-pic.width)//2,y+(size-pic.height)//2),alpha)

def icon(d,x,y,name,c=MUTED):
    # All icons are purpose-drawn for the 12px native TFT grid.
    def line(coords,w=1):d.line([(x+a,y+b) for a,b in coords],fill=c,width=w)
    def rect(a,b,e,f,r=1):d.rounded_rectangle((x+a,y+b,x+e,y+f),r,outline=c,width=1)
    def dot(a,b,r=1):d.ellipse((x+a-r,y+b-r,x+a+r,y+b+r),fill=c)
    if name=="camera":
        rect(0,2,8,10);line([(8,4),(12,2),(12,10),(8,8)])
    elif name=="chip":
        rect(2,2,10,10);rect(4,4,8,8)
        for t in (4,7):line([(t,0),(t,2)]);line([(t,10),(t,12)]);line([(0,t),(2,t)]);line([(10,t),(12,t)])
    elif name=="temp":
        rect(4,0,8,8,2);d.ellipse((x+3,y+6,x+9,y+12),outline=c);line([(6,3),(6,9)],2)
    elif name=="lan":
        rect(3,0,9,4);rect(0,8,4,12);rect(8,8,12,12);line([(6,4),(6,6),(2,6),(2,8)]);line([(6,6),(10,6),(10,8)])
    elif name=="mic":
        rect(4,0,8,8,2);line([(2,5),(2,8),(4,10),(8,10),(10,8),(10,5)]);line([(6,10),(6,12),(3,12),(9,12)])
    elif name=="lock":
        rect(1,5,11,12,2);d.arc((x+3,y,x+9,y+8),180,360,fill=c,width=1);dot(6,8)
    elif name=="check":
        line([(1,6),(4,9),(11,2)],2)
    elif name=="power":
        d.arc((x+1,y+1,x+11,y+11),-45,225,fill=c,width=1);line([(6,0),(6,6)],2)
    elif name=="ram":
        rect(0,2,12,9);line([(3,4),(3,7)]);line([(6,4),(6,7)]);line([(9,4),(9,7)]);line([(2,9),(2,11)]);line([(10,9),(10,11)])

def tag(d,x,y,label,color=TEAL):
    f=font(9,True);w=round(d.textlength(label,font=f))+12
    d.rounded_rectangle((x,y,x+w,y+15),4,fill="#eaf1eb" if color!=AMBER else "#fff0da")
    text(d,(x+6,y+2),label,9,color,True)

def boot(progress,logo,demo=True):
    im=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(im)
    p=min(1,max(0,progress))
    size=round(76+20*p)
    paste_logo(im,logo,(W-size)//2,20+(96-size)//2,size,min(1,.35+p*2))
    text(d,(160,138),"jrcore-edgeAI",21,FG,True,anchor="mm")
    text(d,(160,160),"MicroVision",13,TEAL,anchor="mm")
    bar(d,47,190,226,p,GREEN)
    text(d,(160,207),"STARTING  /  DEMO" if demo else "STARTING",10,MUTED,True,anchor="mm")
    return im

def shutdown_screen(progress,logo,demo=True,detail=None):
    """Visual-only demo; never requests system poweroff."""
    im=Image.new("RGB",(W,H),BG);d=ImageDraw.Draw(im)
    p=min(1,max(0,progress))
    paste_logo(im,logo,118,21,84,max(.35,1-.55*p))
    text(d,(160,124),"jrcore-edgeAI",19,FG,True,anchor="mm")
    icon(d,154,142,"power",TEAL)
    text(d,(160,166),("Preview stopped" if p>=1 else "Shutting down") if demo else "Shutting down" if detail=="Poweroff requested" else "Stopping display",16,FG,True,anchor="mm")
    bar(d,47,190,226,p,GREEN)
    text(d,(160,211),"DEMO  /  DEVICE STAYS ON" if demo else (detail or "Stopping service"),9,MUTED,True,anchor="mm")
    return im

def number(v):
    return type(v) in (int,float) and math.isfinite(v)

def fmt(v):
    return f"{v:.1f}" if number(v) else "--"

def rate(v):
    if not number(v):return "--"
    if v>=1e6:return f"{v/1e6:.1f} Mb/s"
    return f"{v/1e3:.0f} kb/s"

def dashboard(elapsed=0,logo=None,data=None):
    demo=data is None
    if demo:
        data=dict(pin="482619",host="10.77.0.2",capture=15.,ai=14.9 if int(elapsed)%9 else 14.,
            cpu=24+round(3*math.sin(elapsed*.7)),temp=42.5+round(.4*math.sin(elapsed*.2),1),
            ram=1126,ram_total=16384,link=True,link_speed=1000,
            ethernet=dict(available=True,tx_bps=(24+math.sin(elapsed)*2)*1e6,rx_bps=80000),
            recording=True,record_elapsed=int(elapsed)+1480,resolution=[3840,2160],fps=15,
            audio=dict(level_db=-18,gain_db=6),phase="live")
    state="DEMO" if demo or data.get("mock") else "LIVE" if data.get("phase")=="live" and number(data.get("capture")) and data["capture"]>0 and (data.get("ai_mode")=="off" or number(data.get("ai")) and data["ai"]>0) else "WAIT"
    pin=data.get("pin")
    pin=pin[:3]+" "+pin[3:] if isinstance(pin,str) and len(pin)==6 and pin.isascii() and pin.isdigit() else "--- ---"
    host=data.get("host") or "10.77.0.2"
    cpu=data.get("cpu");ram=data.get("ram");ram_total=data.get("ram_total")
    eth=data.get("ethernet") or {};audio=data.get("audio") or {}
    recording=data.get("recording") is True
    seconds=int(max(0,data.get("record_elapsed",0))) if recording and number(data.get("record_elapsed")) else None
    db=audio.get("level_db");gain=audio.get("gain_db")
    link=data.get("link") is True;speed=data.get("link_speed")
    res=data.get("resolution");fps=data.get("fps")
    footer=("4K" if res==[3840,2160] else f"{res[1]}p" if isinstance(res,list) and len(res)==2 else "--")
    if number(fps):footer+=f" {fps:g}FPS"
    # One second per colour, driven by the recording clock, not telemetry refreshes.
    pulse=recording and data.get("phase")=="live" and seconds is not None and seconds%2==0
    background,surface,outline=("#c2162d","#aa1024","#e97784") if pulse else (BG,PANEL,LINE)
    fg,muted,accent=("#ffffff","#ffe9ea","#ffffff") if pulse else (FG,MUTED,TEAL)
    im=Image.new("RGB",(W,H),background);d=ImageDraw.Draw(im)
    paste_logo(im,logo,8,5,26)
    text(d,(41,6),"jrcore-edgeAI",15,fg,True)
    text(d,(41,23),"MicroVision",9,muted)
    tag(d,268,10,state,TEAL if state=="LIVE" else AMBER)
    d.line((8,36,312,36),fill=outline)

    panel(d,(8,41,207,91),surface,outline);panel(d,(213,41,312,91),surface,outline)
    icon(d,16,48,"lock",accent)
    text(d,(34,47),"PAIRING PIN",9,muted,True)
    text(d,(16,58),pin,27,fg,True,True)
    icon(d,220,47,"lan",accent)
    text(d,(238,47),"LAN LINK" if link else "NO LINK",9,accent if link else muted,True)
    text(d,(221,63),host,11,fg,True,True)
    text(d,(221,78),("1 Gbps" if speed==1000 else f"{speed} Mbps") if link and number(speed) and speed>0 else "--",9,muted)

    for x,ic,label,value,unit,c in [(8,"camera","CAPTURE",fmt(data.get("capture")),"fps",accent),(111,"chip","AI ENGINE",fmt(data.get("ai")),"fps",accent),(214,"temp","TEMP",fmt(data.get("temp")),"°C",fg)]:
        panel(d,(x,96,x+98,148),surface,outline)
        icon(d,x+7,103,ic,accent)
        text(d,(x+24,103),label,9,muted,True)
        text(d,(x+7,116),value,22,c,True)
        text(d,(x+90,135),unit,9,muted,anchor="ra")

    # Slim channel strips for CPU, memory and network.
    icon(d,9,155,"chip",muted);text(d,(26,155),f"CPU {cpu:.0f}%" if number(cpu) else "CPU --",10,fg,True)
    bar(d,9,175,83,cpu/100 if number(cpu) else 0,accent)
    icon(d,107,155,"ram",muted);text(d,(123,155),f"RAM {ram/1024:.1f}GB" if number(ram) else "RAM --",10,fg,True)
    bar(d,107,175,90,ram/ram_total if number(ram) and number(ram_total) and ram_total>0 else 0,GREEN)
    for y,label,value in [(152,"TX",eth.get("tx_bps")),(166,"RX",eth.get("rx_bps"))]:
        c=TEAL if eth.get("available") and number(value) and value>0 else MUTED
        d.rounded_rectangle((214,y,235,y+12),2,fill="#dcefe9")
        text(d,(224,y+6),label,8,c,True,anchor="mm")
        text(d,(311,y),rate(value) if eth.get("available") else "--",10,fg,False,True,"ra")

    # Mixer-style meter bridge: dark inset, not a dark dashboard.
    d.rounded_rectangle((8,184,312,214),5,fill="#20312e")
    icon(d,14,190,"mic","#b5cfbf")
    text(d,(31,188),"IN",9,"#e2efea",True)
    level=round(19*max(0,min(1,(db+60)/60))) if number(db) else 0
    for i in range(19):
        x=55+i*9
        c=("#82cf51" if i<13 else "#e8b652" if i<17 else "#e96a65") if i<level else "#40534c"
        d.rounded_rectangle((x,190,x+7,199),1,fill=c)
    for x,s in [(55,"-60"),(112,"-30"),(170,"-12"),(224,"0")]:
        text(d,(x,202),s,8,"#b7cdc4")
    text(d,(305,188),f"{db:+.0f} dB" if number(db) else "SILENT" if audio.get("state")=="live" else "NO AUDIO",10,"#eff7ef",True,anchor="ra")
    text(d,(305,201),f"{gain:+.0f} dB" if number(gain) else "--",9,"#b7cdc4",anchor="ra")

    d.rounded_rectangle((8,220,66,235),3,fill="#f6e2e1" if recording else "#dcefe9")
    d.ellipse((14,225,19,230),fill=RED if recording else TEAL)
    text(d,(25,222),"REC" if recording else "IDLE",9,RED if recording else TEAL,True)
    text(d,(75,221),f"{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}" if seconds is not None else "--:--:--",12,fg,True,True)
    text(d,(312,222),footer,10,accent,True,anchor="ra")
    return im

class TFT:
    def __enter__(self):
        import gpiod
        import spidev
        from gpiod.line import Direction,Value
        self.Value=Value
        for path in glob.glob("/dev/gpiochip*"):
            try:
                with gpiod.Chip(path) as chip:
                    if "rp1" in chip.get_info().label.lower():
                        self.chip=path;break
            except OSError:
                continue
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
    p.add_argument("--preview-only",type=Path,help="Save dashboard, boot and shutdown PNGs without hardware")
    args=p.parse_args();logo=load_logo(args.logo)
    if args.preview_only:
        dashboard(6,logo).save(args.preview_only)
        boot(1,logo).save(args.preview_only.with_name(args.preview_only.stem+"_boot.png"))
        shutdown_screen(.55,logo).save(args.preview_only.with_name(args.preview_only.stem+"_shutdown.png"))
        return
    with TFT() as display:
        try:
            # Show the splash for five seconds after its first transfer.
            prev=boot(0,logo)
            display.update(prev,None)
            boot_start=time.monotonic()
            for step in range(1,25):
                target=boot_start+step*.2
                time.sleep(max(0,target-time.monotonic()))
                if time.monotonic()>=boot_start+5:break
                im=boot(step/24,logo)
                display.update(im,prev);prev=im
            time.sleep(max(0,boot_start+5-time.monotonic()))
            start=time.monotonic();prev=None
            while True:
                now=time.monotonic();im=dashboard(now-start,logo)
                n=display.update(im,prev);prev=im
                print(f"DEMO | SPI payload {n:,} bytes | draw+transfer {(time.monotonic()-now)*1000:.1f} ms",flush=True)
                time.sleep(max(0,.5-(time.monotonic()-now)))
        except KeyboardInterrupt:
            print("\nShowing shutdown preview (device stays on).",flush=True)
            prev=None;start=time.monotonic()
            for step in range(13):
                target=start+step*.25
                time.sleep(max(0,target-time.monotonic()))
                im=shutdown_screen(step/12,logo)
                display.update(im,prev);prev=im
            time.sleep(.5)
            print("Display preview stopped.",flush=True)

if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:print("\nDisplay preview stopped.")
