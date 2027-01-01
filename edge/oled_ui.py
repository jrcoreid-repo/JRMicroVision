"""JR-CORE 128x64 monochrome instrument UI; renderer independent of I2C."""
from functools import lru_cache
import base64
import math
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 128, 64
# One-bit bitmaps sampled from the supplied JR-CORE green/white app logo.
# No external font files, network assets or desktop dependency on the edge.
_LARGE = "AAAAAAAAAAAAAAAAAAwPz//wAB4Ph//wAB8PB//wAB8PB//wAB4Ph//wAAwPz+/wHAQP34PwPgQP34PwPgQPz4PwPx4PhwPwCP8PAG/wAH+OAf/wAH+OAf/wAH+OAf/wAH+OAf/wAP+OAP/wHZ8PAgfwPgEPf4PwPgEOf4PwPgCO/4PwHACM/8fwAABN///wAABJ///wAAAx///wAABJ///wAACM///wAACO///wAACO///wAADM///wAABp///wAAAz///wAAAP///wAAAAAAAAAAAAAAAA"
_SMALL = "AAAADZ8ACZ8AYfMADZcAHQ8ADZMAYfMAAf8AAP8AAf8AAf8AAAAA"

@lru_cache(maxsize=2)
def _mark(large=False):
    return Image.frombytes("1", (46,36) if large else (17,13),
                           base64.b64decode(_LARGE if large else _SMALL))

# 5x7 pixel alphabet. Every lit pixel is deliberate; no tiny anti-aliased
# strokes disappear when converted to an SSD1306/SH1106 one-bit buffer.
_GLYPHS={
    "A":(14,17,17,31,17,17,17), "B":(30,17,17,30,17,17,30),
    "C":(14,17,16,16,16,17,14), "D":(30,17,17,17,17,17,30),
    "E":(31,16,16,30,16,16,31), "F":(31,16,16,30,16,16,16),
    "G":(14,17,16,23,17,17,15), "H":(17,17,17,31,17,17,17),
    "I":(14,4,4,4,4,4,14), "J":(7,2,2,2,18,18,12),
    "K":(17,18,20,24,20,18,17), "L":(16,16,16,16,16,16,31),
    "M":(17,27,21,21,17,17,17), "N":(17,25,21,19,17,17,17),
    "O":(14,17,17,17,17,17,14), "P":(30,17,17,30,16,16,16),
    "Q":(14,17,17,17,21,18,13), "R":(30,17,17,30,20,18,17),
    "S":(15,16,16,14,1,1,30), "T":(31,4,4,4,4,4,4),
    "U":(17,17,17,17,17,17,14), "V":(17,17,17,17,17,10,4),
    "W":(17,17,17,21,21,21,10), "X":(17,17,10,4,10,17,17),
    "Y":(17,17,10,4,4,4,4), "Z":(31,1,2,4,8,16,31),
    "0":(14,17,19,21,25,17,14), "1":(4,12,4,4,4,4,14),
    "2":(14,17,1,2,4,8,31), "3":(30,1,1,14,1,1,30),
    "4":(2,6,10,18,31,2,2), "5":(31,16,16,30,1,1,30),
    "6":(14,16,16,30,17,17,14), "7":(31,1,2,4,8,8,8),
    "8":(14,17,17,14,17,17,14), "9":(14,17,17,15,1,1,14),
    "e":(0,0,14,17,31,16,14), "d":(1,1,15,17,17,17,15),
    "g":(0,15,17,17,15,1,14), "k":(16,16,18,20,24,20,18),
    ".":(0,0,0,0,0,12,12), "-":(0,0,0,31,0,0,0),
    ":":(0,12,12,0,12,12,0), "/":(1,1,2,4,8,16,16),
    "<":(2,4,8,16,8,4,2), ">":(8,4,2,1,2,4,8),
    "%":(17,2,4,8,17,0,0), " ":(0,0,0,0,0,0,0),
    "?":(14,17,1,2,4,0,4)
}

def _text(d, xy, value, size=9, align="left", fill=255):
    value=str(value)
    scale=2 if size>=14 else 1
    width=max(0,len(value)*6-1)*scale
    x,y=xy
    if align=="center": x-=width//2
    elif align=="right": x-=width
    for i,ch in enumerate(value):
        for row,bits in enumerate(_GLYPHS.get(ch,_GLYPHS.get(ch.upper(),_GLYPHS["?"]))):
            for col in range(5):
                if bits & (1<<(4-col)):
                    px,py=x+(i*6+col)*scale,y+row*scale
                    d.rectangle((px,py,px+scale-1,py+scale-1),fill=fill)

def _num(v, digits=1, default="--"):
    if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v>=0:
        return f"{v:.{digits}f}"
    return default

def _rate(v):
    if _num(v) == "--": return "--"
    if v >= 100_000_000: return f"{v/1e6:.0f}M"
    if v >= 1_000_000: return f"{v/1e6:.1f}M"
    if v >= 100_000: return f"{v/1e3:.0f}k"
    if v >= 1_000: return f"{v/1e3:.1f}k"
    return f"{v:.0f}"

def _header(im,d,label):
    im.paste(_mark().convert("L"), (1,0))
    _text(d,(22,2),"JRCORE LAB",9)
    # Inverted mode label: still clean and readable on 1-bit display.
    w = max(24, len(label)*6+8)
    d.rectangle((127-w,0,127,12),fill=255)
    _text(d,(127-w//2,2),label,9,"center",0)
    d.line((0,14,127,14),fill=255)

_SEGMENTS = {
    "0":"ab cdef".replace(" ",""),"1":"bc","2":"abged","3":"abgcd",
    "4":"fgbc","5":"afgcd","6":"afgecd","7":"abc","8":"abcdefg",
    "9":"abfgcd","-":"g"
}

def _digit(d,x,y,digit):
    # 11x21 beveled seven-segment digit with a one-pixel gap.
    segments={
        "a":((x+2,y),(x+8,y),(x+9,y+1),(x+8,y+2),(x+2,y+2),(x+1,y+1)),
        "g":((x+2,y+9),(x+8,y+9),(x+9,y+10),(x+8,y+11),(x+2,y+11),(x+1,y+10)),
        "d":((x+2,y+18),(x+8,y+18),(x+9,y+19),(x+8,y+20),(x+2,y+20),(x+1,y+19)),
        "f":((x,y+2),(x+1,y+3),(x+1,y+7),(x,y+8)),
        "b":((x+10,y+2),(x+9,y+3),(x+9,y+7),(x+10,y+8)),
        "e":((x,y+11),(x+1,y+12),(x+1,y+16),(x,y+17)),
        "c":((x+10,y+11),(x+9,y+12),(x+9,y+16),(x+10,y+17)),
    }
    for seg in _SEGMENTS.get(digit,"g"):
        d.polygon(segments[seg],fill=255)

def _footer(d,left,right=""):
    d.line((0,52,127,52),fill=255)
    _text(d,(2,55),left,9)
    if right:
        _text(d,(125,55),right,9,"right")

def _status(net):
    if net.get("available"): return "LAN UP"
    if net.get("reason")=="link_down": return "LAN DOWN"
    if net.get("reason")=="warming_up": return "LAN UP"
    if net.get("reason")=="mock":return "MOCK"
    return "LAN --"

def screen(page, pin, host, data=None):
    """Return exactly 128x64 mode '1'; data values are observed, never invented."""
    data=data or {}; net=data.get("ethernet") or {}
    im=Image.new("L",(WIDTH,HEIGHT),0); d=ImageDraw.Draw(im)
    if page in ("boot","stale","stop"):
        im.paste(_mark(True).convert("L"),(3,4))
        _text(d,(55,5),"JRCORE",14)
        _text(d,(55,22),"edgeAI",16)
        _text(d,(55,39),"MICROVISION",8)
        d.line((0,51,127,51),fill=255)
        _text(d,(64,55),{"boot":"INITIALIZING","stale":"STATUS UNAVAILABLE","stop":"ENGINE STOPPED"}[page],9,"center")
    elif page=="pair":
        _header(im,d,"PAIR")
        _text(d,(64,18),"6-DIGIT ACCESS PIN",8,"center")
        value=pin if isinstance(pin,str) and len(pin)==6 and pin.isascii() and pin.isdigit() else "------"
        for i, digit in enumerate(value):
            _digit(d, 20+i*15,29,digit)
        _footer(d,str(host),_status(net))
    elif page=="system":
        _header(im,d,"SYS")
        d.line((63,18,63,40),fill=255)
        _text(d,(2,17),"CAM FPS",9); _text(d,(66,17),"AI FPS",9)
        _text(d,(31,28),_num(data.get("capture")),15,"center")
        _text(d,(95,28),_num(data.get("ai")),15,"center")
        d.line((0,44,127,44),fill=255)
        _text(d,(2,47),"CPU",8)
        cpu=data.get("cpu"); val=_num(cpu,0)
        d.rectangle((2,57,60,62),outline=255)
        if val!="--":
            n=int(min(100,max(0,cpu))/100*57)
            if n: d.rectangle((3,58,2+n,61),fill=255)
        _text(d,(60,47),val+"%" if val!="--" else "--",8,"right")
        _text(d,(68,47),"TEMP",8)
        _text(d,(125,55),_num(data.get("temp"))+"C" if _num(data.get("temp"))!="--" else "--",10,"right")
    elif page=="network":
        _header(im,d,"LAN")
        d.line((63,18,63,50),fill=255)
        _text(d,(3,18),"TX > BPS",9); _text(d,(66,18),"< RX BPS",9)
        _text(d,(31,31),_rate(net.get("tx_bps")) if net.get("available") else "--",14,"center")
        _text(d,(95,31),_rate(net.get("rx_bps")) if net.get("available") else "--",14,"center")
        _footer(d,str(host),_status(net))
    elif page=="record":
        _header(im,d,"REC")
        d.ellipse((3,22,13,32),fill=255)
        _text(d,(18,18),"REC",15)
        _text(d,(64,23),"ACTIVE",9)
        _text(d,(3,41),"ARCH FPS",9)
        _text(d,(125,36),_num(data.get("archive")),14,"right")
        _footer(d,"SOURCE LOG",_status(net))
    else:
        raise ValueError("Unknown OLED page: "+page)
    return im.point(lambda p: 255 if p>=130 else 0,mode="1")

def choose_page(elapsed, fresh, data, has_status):
    if not has_status:return "boot"
    if not fresh:return "stale"
    # Keep the PIN visible for most idle time. During recording alternate the
    # REC status, system telemetry, and a brief pairing view.
    if data.get("recording"):
        page=elapsed%16
        return "record" if page<7 else "system" if page<11 else "network" if page<14 else "pair"
    page=elapsed%18
    return "pair" if page<10 else "system" if page<14 else "network"
