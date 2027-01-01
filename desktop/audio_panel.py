"""Compact native audio monitor; transport will supply bounded real snapshots.

No microphone access, network request, DSP loop or animation on its own.
A missing feed is not silence or a synthetic level reading.
"""
import math
from qt_compat import QtCore as C, QtGui as G, QtWidgets as W, Qt, Signal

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
    settings_requested=Signal()
    def __init__(self,parent=None):
        super().__init__(parent)
        self.snapshot=None
        self.setFixedHeight(66)
        self.settings=W.QPushButton("Audio settings",self)
        self.settings.setAccessibleName("Audio settings")
        self.settings.setFixedSize(104,21)
        self.settings.setStyleSheet("QPushButton {background:#213238;color:#cbdad9;border:1px solid #3c5156;border-radius:4px;font-size:10px;padding:0 5px;} QPushButton:hover {background:#2b4646;border-color:#75bfae;}")
        self.settings.clicked.connect(lambda _=False:self.settings_requested.emit())
        self.settings.setToolTip("Audio source, gain and capture controls")
        self.settings.move(max(0,self.width()-112),4)
        self.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Fixed)
        self.setAccessibleName("Audio input: no audio stream")
        self.setToolTip("USB audio from jrcore-edgeAI. Live transport is not enabled in the current device build.")
    def resizeEvent(self,event):
        self.settings.move(max(0,self.width()-112),4)
        super().resizeEvent(event)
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
        panel(C.QRectF(.5,.5,w-1,h-1),"#101b20","#263940",5)
        # Mic glyph and compact header.
        p.setPen(G.QPen(G.QColor("#63d4bc"),1.2));p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(C.QRectF(10,8,6,10),3,3);p.drawArc(C.QRectF(7.5,11,11,11),180*16,180*16);p.drawLine(C.QPointF(13,22),C.QPointF(13,24))
        label(C.QRectF(24,6,90,20),"AUDIO INPUT",10,"#9dc5bc",True)
        status="No audio stream"
        if self.snapshot:
            rate,ch,_,rms,peak=self.snapshot
            mode="Mono" if ch==1 else "Stereo" if ch==2 else f"{ch} ch"
            status=f"{rate/1000:g} kHz · {mode}"
        label(C.QRectF(116,5,max(0,w-236),20),status,11,"#70e0c3" if self.snapshot else "#8ea3ab",False,Qt.AlignRight|Qt.AlignVCenter)
        # A common plot row: waveform and segmented digital level.
        level_w=min(184,max(105,int(w*.30)))
        wave=C.QRectF(9,29,max(1,w-level_w-24),28);meter=C.QRectF(w-level_w-8,29,level_w,28)
        panel(wave,"#0a1418","#243a40",3)
        mid=wave.center().y()
        p.setPen(G.QPen(G.QColor("#344e54"),.8));p.drawLine(C.QPointF(wave.left()+3,mid),C.QPointF(wave.right()-3,mid))
        if self.snapshot:
            bins=self.snapshot[2]
            p.setPen(G.QPen(G.QColor("#63d4bc"),1.25))
            for i,(lo,hi) in enumerate(bins):
                x=wave.left()+4+(wave.width()-8)*(i+.5)/len(bins)
                p.drawLine(C.QPointF(x,mid-hi*11),C.QPointF(x,mid-lo*11))
        # No fabricated measurement in idle state: all segments off, value —.
        label(C.QRectF(meter.left(),meter.top(),42,12),"LEVEL",9,"#8ea3ab",True)
        level_text="—"
        if self.snapshot:
            rms=self.snapshot[3];peak=self.snapshot[4]
            level_text=("CLIP" if peak is not None and peak>=-.1 else f"{rms:.1f} dBFS" if rms is not None else "Below floor")
        label(C.QRectF(meter.left()+42,meter.top()-1,meter.width()-42,13),level_text,10,"#ff8272" if "CLIP" in level_text else "#cfdfdc",False,Qt.AlignRight|Qt.AlignVCenter)
        rms=self.snapshot[3] if self.snapshot else None
        for i in range(24):
            threshold=FLOOR_DB+(i+1)*(-FLOOR_DB)/24
            active=rms is not None and rms>=threshold
            color=("#f36c60" if threshold>=-3 else "#e6b94d" if threshold>=-12 else "#36ce9a") if active else "#24363b"
            x=meter.left()+meter.width()*i/24
            panel(C.QRectF(x,meter.top()+16,max(1,meter.width()/24-1.3),10),color,None,1)
        if self.snapshot and self.snapshot[4] is not None:
            peak=self.snapshot[4]
            x=meter.left()+max(0,min(1,(peak-FLOOR_DB)/(-FLOOR_DB)))*(meter.width()-1)
            p.setPen(G.QPen(G.QColor("#ff8272" if peak>=-.1 else "#d9f3e9"),1.4))
            p.drawLine(C.QPointF(x,meter.top()+14),C.QPointF(x,meter.bottom()))
        p.end()


class AudioSettingsDialog(W.QDialog):
    """Prepared gain controls. No backend claim until device acknowledges support.

    Future transport supplies an actual capability and an asynchronous Apply
    adapter. Current builds deliberately show unavailable controls, ensuring
    a displayed zero or user selection is never mistaken for device gain.
    """
    def __init__(self,parent=None,snapshot=None):
        super().__init__(parent)
        self.setWindowTitle("Audio settings");self.setMinimumWidth(440)
        layout=W.QVBoxLayout(self);layout.setContentsMargins(20,20,20,20);layout.setSpacing(12)
        title=W.QLabel("Audio input");title.setObjectName("title");layout.addWidget(title)
        source=W.QLabel("No live audio source" if snapshot is None else f"{snapshot[0]/1000:g} kHz · {snapshot[1]} channel(s)")
        source.setObjectName("muted");layout.addWidget(source)
        form=W.QFormLayout()
        self.gain=W.QSlider(Qt.Horizontal);self.gain.setRange(-24,24);self.gain.setValue(0);self.gain.setEnabled(False)
        self.gain.setAccessibleName("Input gain in decibels")
        value=W.QLabel("— dB");value.setMinimumWidth(56)
        row=W.QHBoxLayout();row.addWidget(self.gain,1);row.addWidget(value)
        form.addRow("Gain",row);layout.addLayout(form)
        self.status=W.QLabel("Gain control is not available on the current jrcore-edgeAI audio transport.")
        self.status.setWordWrap(True);self.status.setObjectName("muted");layout.addWidget(self.status)
        note=W.QLabel("Native microphone input gain will depend on device support. Digital gain cannot restore clipped audio or improve the original signal-to-noise ratio. Original PCM stays unchanged by software gain; any later adjustment will be documented.")
        note.setWordWrap(True);note.setObjectName("muted");layout.addWidget(note)
        row=W.QHBoxLayout();self.reset=W.QPushButton("Reset gain");self.reset.setEnabled(False)
        self.apply=W.QPushButton("Apply");self.apply.setObjectName("primary");self.apply.setEnabled(False)
        close=W.QPushButton("Close");close.clicked.connect(self.reject)
        row.addWidget(self.reset);row.addStretch();row.addWidget(self.apply);row.addWidget(close);layout.addLayout(row)
