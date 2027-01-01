"""Compact native audio monitor; transport will supply bounded real snapshots.

No microphone access, network request, DSP loop or animation on its own.
A missing feed is not silence or a synthetic level reading.
"""
import math
from qt_compat import QtCore as C, QtGui as G, QtWidgets as W, Qt

MAX_BINS=128
FLOOR_DB=-60.0

def finite(value):
    return type(value) in (int,float) and math.isfinite(value)

def normalize_snapshot(data):
    """Validate a block envelope and genuine level measurements from future transport.

    bins: up to 128 (minimum, maximum) PCM values normalized to [-1,1].
    rms_dbfs and peak_dbfs: finite dBFS, or None for below measurement floor.
    """
    if not isinstance(data,dict):return None
    rate=data.get("sample_rate");channels=data.get("channels")
    bins=data.get("bins")
    if type(rate) is not int or not 8000<=rate<=384000 or type(channels) is not int or not 1<=channels<=32:return None
    if not isinstance(bins,(list,tuple)) or not 1<=len(bins)<=MAX_BINS:return None
    cleaned=[]
    for pair in bins:
        if not isinstance(pair,(list,tuple)) or len(pair)!=2 or not all(finite(v) for v in pair):return None
        lo,hi=pair
        if not -1<=lo<=hi<=1:return None
        cleaned.append((float(lo),float(hi)))
    rms=data.get("rms_dbfs");peak=data.get("peak_dbfs")
    for v in (rms,peak):
        if v is not None and (not finite(v) or v>0 or v< -300):return None
    if rms is not None and peak is not None and rms>peak+0.1:return None
    return (rate,channels,tuple(cleaned),rms,peak)

class AudioPanel(W.QWidget):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.snapshot=None
        self.setFixedHeight(66)
        self.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Fixed)
        self.setAccessibleName("Audio input: no audio stream")
        self.setToolTip("USB audio from jrcore-edgeAI. Live transport is not enabled in the current device build.")
    def set_snapshot(self,data):
        """Call from GUI thread with newest complete envelope, or None on loss."""
        value=normalize_snapshot(data)
        if value==self.snapshot:return
        self.snapshot=value
        self.setAccessibleName("Audio input: live" if value is not None else "Audio input: no audio stream")
        self.setToolTip("Waveform and measured digital input level (dBFS)" if value is not None else "USB audio from jrcore-edgeAI. No audio received.")
        self.update()
    def paintEvent(self,event):
        p=G.QPainter(self);p.setRenderHint(G.QPainter.Antialiasing,True)
        w=self.width();h=self.height()
        if w<10:return
        def label(rect,s,size=11,color="#65767c",bold=False,flags=Qt.AlignLeft|Qt.AlignVCenter):
            f=G.QFont("Segoe UI");f.setPixelSize(size);f.setBold(bold)
            p.setFont(f);p.setPen(G.QColor(color));p.drawText(rect,flags,s)
        def panel(rect,color,stroke=None,radius=4):
            p.setPen(G.QColor(stroke) if stroke else Qt.NoPen);p.setBrush(G.QColor(color));p.drawRoundedRect(rect,radius,radius)
        panel(C.QRectF(.5,.5,w-1,h-1),"#ffffff","#dbe3e2",8)
        # Mic glyph and compact header.
        p.setPen(G.QPen(G.QColor("#168675"),1.2));p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(C.QRectF(10,8,6,10),3,3);p.drawArc(C.QRectF(7.5,11,11,11),180*16,180*16);p.drawLine(C.QPointF(13,22),C.QPointF(13,24))
        label(C.QRectF(24,6,90,20),"AUDIO INPUT",10,"#526b6b",True)
        status="No audio stream"
        if self.snapshot:
            rate,ch,_,rms,peak=self.snapshot
            mode="Mono" if ch==1 else "Stereo" if ch==2 else f"{ch} ch"
            status=f"{rate/1000:g} kHz · {mode}"
        label(C.QRectF(116,6,max(0,w-126),20),status,11,"#168675" if self.snapshot else "#65767c",False,Qt.AlignRight|Qt.AlignVCenter)
        # A common plot row: waveform and segmented digital level.
        level_w=min(184,max(105,int(w*.30)))
        wave=C.QRectF(9,29,max(1,w-level_w-24),28);meter=C.QRectF(w-level_w-8,29,level_w,28)
        panel(wave,"#eff5f3")
        mid=wave.center().y()
        p.setPen(G.QPen(G.QColor("#c4d9d3"),.8));p.drawLine(C.QPointF(wave.left()+3,mid),C.QPointF(wave.right()-3,mid))
        if self.snapshot:
            bins=self.snapshot[2]
            p.setPen(G.QPen(G.QColor("#168675"),1.25))
            for i,(lo,hi) in enumerate(bins):
                x=wave.left()+4+(wave.width()-8)*(i+.5)/len(bins)
                p.drawLine(C.QPointF(x,mid-hi*11),C.QPointF(x,mid-lo*11))
        # No fabricated measurement in idle state: all segments off, value —.
        label(C.QRectF(meter.left(),meter.top(),42,12),"LEVEL",9,"#65767c",True)
        level_text="—"
        if self.snapshot:
            rms=self.snapshot[3];peak=self.snapshot[4]
            level_text=(f"{rms:.1f} dBFS" if rms is not None else "Below floor") + (" · CLIP" if peak is not None and peak>=-.1 else "")
        label(C.QRectF(meter.left()+42,meter.top()-1,meter.width()-42,13),level_text,10,"#b94e49" if "CLIP" in level_text else "#526b6b",False,Qt.AlignRight|Qt.AlignVCenter)
        rms=self.snapshot[3] if self.snapshot else None
        for i in range(24):
            threshold=FLOOR_DB+(i+1)*(-FLOOR_DB)/24
            active=rms is not None and rms>=threshold
            color=("#d96f65" if threshold>=-3 else "#d6ab37" if threshold>=-12 else "#168675") if active else "#e1e9e6"
            x=meter.left()+meter.width()*i/24
            panel(C.QRectF(x,meter.top()+16,max(1,meter.width()/24-1.3),10),color,None,1)
        if self.snapshot and self.snapshot[4] is not None:
            peak=self.snapshot[4]
            x=meter.left()+max(0,min(1,(peak-FLOOR_DB)/(-FLOOR_DB)))*(meter.width()-1)
            p.setPen(G.QPen(G.QColor("#b94e49" if peak>=-.1 else "#526b6b"),1.4))
            p.drawLine(C.QPointF(x,meter.top()+14),C.QPointF(x,meter.bottom()))
        p.end()
