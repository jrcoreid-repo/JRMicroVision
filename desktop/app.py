#!/usr/bin/env python3
"""JR-CORE MicroVision - standalone native Qt operator console."""
import argparse
from collections import deque
from pathlib import Path
import os
import sys
import time

# Works from source, PyInstaller includes shared recorder modules via --paths edge.
EDGE=Path(__file__).resolve().parents[1]/"edge"
if EDGE.is_dir():sys.path.insert(0,str(EDGE))
from qt_compat import QtCore as C, QtGui as G, QtWidgets as W, Qt, BINDING, run_app, run_dialog
from network import PairAttempt, Receiver, ShutdownAttempt, TrafficActivity, TrafficPulse, ethernet_display
from render import RenderWorker, Layers
from recording import Recorder, Options, FINALIZING, find_ffmpeg
from widgets import VideoWidget, FacesWidget, fmt
from camera_settings import CameraDialog
from analysis_dialog import AnalysisDialog
from audio_panel import AudioPanel, AudioSettingsDialog
import brand

VERSION="0.2.0-dev"

STYLE="""
QWidget { font-family: 'Segoe UI', 'DejaVu Sans'; font-size: 13px; color: #182a30; }
QMainWindow, QScrollArea, QWidget#content { background:#f4f7f6; }
QFrame#surface { background:white; border:1px solid #dbe3e2; border-radius:10px; }
QLabel#title { font-size:20px; font-weight:700; }
QLabel#muted { color:#65767c; font-size:11px; }
QLabel#metric { font-size:13px; color:#168675; font-weight:700; }
QLabel#section { font-size:15px; font-weight:700; }
QPushButton { border:1px solid #cddad7; border-radius:6px; background:white; padding:6px 11px; }
QPushButton:hover { background:#e9f5f1; border-color:#168675; }
QPushButton:checked { background:#dcefe9; border-color:#168675; color:#126b5a; }
QPushButton#primary { background:#168675; color:white; border-color:#168675; font-weight:600; }
QPushButton#primary:disabled { color:#a1abaa; background:#e9edec; border-color:#dee5e4; }
QPushButton#danger { color:#ba4e49; }
QPushButton#power { color:#a84940; border:1px solid #e1c6c2; background:#fffafa; }
QPushButton#power:hover { background:#fcebe8; border-color:#ba4e49; }
QPushButton#power:disabled { background:#f4f7f6; color:#a1abaa; border-color:#dbe3e2; }
QFrame#overlayGroup { background:#edf3f1; border:1px solid #dbe3e2; border-radius:8px; }
QFrame#overlayGroup QPushButton { padding:5px 7px; border-radius:5px; }
QFrame#cameraTools QPushButton { padding:6px 8px; }
QPushButton:disabled { color:#a1abaa; background:#e9edec; border-color:#dee5e4; }
QLineEdit,QComboBox,QSpinBox { border:1px solid #cddad7; border-radius:6px; background:white; padding:5px 8px; }
QCheckBox { spacing:7px; }
QScrollArea { border:0; background:#f4f7f6; }
QSplitter::handle { background:#dbe3e2; }
QSplitter::handle:hover { background:#168675; }
QLabel#group { color:#65767c; font-size:10px; font-weight:700; }
QStatusBar { background:#fff; border-top:1px solid #dbe3e2; }
QScrollBar:vertical { width:10px; background:#e9eeed; }
QScrollBar::handle:vertical { background:#bacbc7; min-height:28px; border-radius:5px; }
"""
def label(value,name=None):
    w=W.QLabel(value)
    if name:w.setObjectName(name)
    return w
def control_icon(kind,color="#526b6b"):
    """Small native vector glyphs, rasterized once; no web fonts or extra dependencies."""
    px=G.QPixmap(32,32);px.fill(Qt.transparent)
    p=G.QPainter(px);p.setRenderHint(G.QPainter.Antialiasing);p.scale(2,2)
    pen=G.QPen(G.QColor(color),1.35);pen.setCapStyle(Qt.RoundCap);pen.setJoinStyle(Qt.RoundJoin);p.setPen(pen)
    def line(a,b,c,d):p.drawLine(C.QPointF(a,b),C.QPointF(c,d))
    def rect(x,y,w,h):p.drawRect(C.QRectF(x,y,w,h))
    def circle(x,y,r):p.drawEllipse(C.QPointF(x,y),r,r)
    if kind=="pose":
        circle(8,2.8,1.6);line(8,5,8,10);line(3,7,8,5.5);line(8,5.5,13,7);line(8,10,4.5,14);line(8,10,11.5,14)
    elif kind=="face":
        for x,y,dx,dy in ((2,2,1,1),(14,2,-1,1),(2,14,1,-1),(14,14,-1,-1)):
            line(x,y,x+3*dx,y);line(x,y,x,y+3*dy)
        circle(5.5,6.2,.55);circle(10.5,6.2,.55);p.drawArc(C.QRectF(5,7,6,5),200*16,140*16)
    elif kind=="mesh":
        points=((8,2),(2.5,5),(2.5,11),(8,14),(13.5,11),(13.5,5),(8,8))
        for i in range(6):
            a=points[i];b=points[(i+1)%6];line(*a,*b);line(*a,*points[6])
        for x,y in points:circle(x,y,.5)
    elif kind=="head":
        line(8,8,14,8);line(8,8,8,2);line(8,8,3,13);circle(8,8,1)
    elif kind=="heat":
        for x,y,r in ((8,8,5.6),(8,8,3.6),(8,8,1.5)):circle(x,y,r)
    elif kind=="camera":
        # Three adjustment sliders.
        for y,x in ((3.5,6),(8,10),(12.5,5)):
            line(2,y,x-1.6,y);line(x+1.6,y,14,y);circle(x,y,1.5)
    elif kind=="full":
        for x,y,dx,dy in ((2,2,1,1),(14,2,-1,1),(2,14,1,-1),(14,14,-1,-1)):
            line(x,y,x+4*dx,y);line(x,y,x,y+4*dy)
    elif kind=="record":
        p.setBrush(G.QColor(color));circle(8,8,4.5)
    elif kind=="stop":
        p.setBrush(G.QColor(color));rect(4,4,8,8)
    elif kind=="power":
        line(8,1.7,8,8);p.drawArc(C.QRectF(2.4,2.4,11.2,11.2),125*16,290*16)
    elif kind=="link":
        p.drawRoundedRect(C.QRectF(2,5,6,6),1.5,1.5);p.drawRoundedRect(C.QRectF(8,5,6,6),1.5,1.5);line(6,8,10,8)
    elif kind=="analysis":
        line(2,2,2,14);line(2,14,14,14);line(4,11,7,7);line(7,7,10,9);line(10,9,14,4)
    elif kind=="folder":
        p.drawRoundedRect(C.QRectF(1.7,5,12.6,8),1,1);line(2,5,2,3);line(2,3,6,3);line(6,3,8,5)
    p.end()
    px.setDevicePixelRatio(2);return G.QIcon(px)
def button(value,name=None,check=False,icon=None):
    w=W.QPushButton(value)
    if name:w.setObjectName(name)
    w.setCheckable(check)
    if icon:
        w.setIcon(control_icon(icon,"#ffffff" if name=="primary" else "#a84940" if name in ("danger","power") else "#526b6b"))
        w.setIconSize(C.QSize(15,15))
    return w
def surface():
    frame=W.QFrame();frame.setObjectName("surface");return frame

class ElideLabel(W.QLabel):
    """Keep status compact; full error/path remains available in the tooltip."""
    def __init__(self,value=""):
        super().__init__()
        self._full=""
        self.setObjectName("muted")
        self.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Preferred)
        self.setText(value)
    def setText(self,value):
        value=str(value)
        if value==self._full:return
        self._full=value;self.setToolTip(value);self._refresh()
    def _refresh(self):
        super().setText(self.fontMetrics().elidedText(self._full,Qt.ElideMiddle,max(0,self.width()-4)))
    def resizeEvent(self,e):
        super().resizeEvent(e);self._refresh()

class FullscreenDialog(W.QDialog):
    """True aspect-fit video; close button overlays instead of stealing height."""
    def __init__(self,parent,on_paint,frame):
        super().__init__(parent)
        self.setWindowTitle("MicroVision live video")
        self.setWindowIcon(parent.windowIcon())
        self.setStyleSheet("QDialog {background:#101b20;}")
        layout=W.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0);layout.setSpacing(0)
        self.video=VideoWidget(on_paint);self.video.setMinimumSize(0,0)
        layout.addWidget(self.video,1);self.video.set_frame(frame)
        self.exit=button("Exit fullscreen · Esc");self.exit.setParent(self)
        self.exit.clicked.connect(self.close)
        self.exit.setStyleSheet("QPushButton {background:#d91a2429;color:#fff;border:1px solid #6a7b80;padding:7px 10px;}")
        self.exit.adjustSize();self.exit.raise_()
    def resizeEvent(self,e):
        super().resizeEvent(e)
        if hasattr(self,"exit"):
            self.exit.move(self.width()-self.exit.width()-10,10);self.exit.raise_()

class RecordingDialog(W.QDialog):
    def __init__(self,parent,root):
        super().__init__(parent);self.setWindowTitle("Start research session");self.setMinimumWidth(480)
        layout=W.QVBoxLayout(self);layout.setContentsMargins(20,20,20,20);layout.setSpacing(12)
        form=W.QFormLayout();rootrow=W.QHBoxLayout();self.path=W.QLineEdit(str(root));browse=button("Browse")
        browse.clicked.connect(self.browse);rootrow.addWidget(self.path,1);rootrow.addWidget(browse)
        form.addRow("Save folder",rootrow)
        self.split=W.QComboBox()
        for name,n in (("1 minute",60),("5 minutes",300),("10 minutes",600),("15 minutes",900)):self.split.addItem(name,n)
        self.split.setCurrentIndex(0);form.addRow("Segment every",self.split)
        try:import PIL;has_pillow=True
        except ImportError:has_pillow=False
        self.face_consent=W.QCheckBox("Save face crop dataset (separate consent confirmed)")
        self.face_consent.setEnabled(has_pillow)
        self.photos=W.QComboBox()
        for name,n in (("5 sec",5),("10 sec",10),("30 sec",30),("60 sec",60)):self.photos.addItem(name,n)
        self.photos.setEnabled(False);self.face_consent.toggled.connect(self.photos.setEnabled)
        self.face_consent.setToolTip("Enable only if participants separately consent to identifiable face photos.")
        layout.addLayout(form)
        archive_note=label("Always saved: clean 4K source and time-series data. No 720p video archives.","muted")
        archive_note.setWordWrap(True);layout.addWidget(archive_note)
        render_note=label("No video rendering on Stop. Open Analysis & Render later for annotated video and graphs.","muted");render_note.setWordWrap(True);layout.addWidget(render_note)
        self.consent=W.QCheckBox("Participants consented to research recording")
        layout.addWidget(self.consent);layout.addWidget(self.face_consent)
        crop_row=W.QHBoxLayout();crop_row.addWidget(label("Face crop interval"));crop_row.addWidget(self.photos);crop_row.addStretch();layout.addLayout(crop_row)
        crop_note=label("CSV and opted-in crops process in the background as segments close. Files are identifiable research data.","muted");crop_note.setWordWrap(True);layout.addWidget(crop_note)
        note=label("Files stay on this laptop. Model scores are experimental visual categories, not measurements of internal emotion or student performance.","muted");note.setWordWrap(True);layout.addWidget(note)
        controls=W.QDialogButtonBox(W.QDialogButtonBox.Ok|W.QDialogButtonBox.Cancel);controls.button(W.QDialogButtonBox.Ok).setText("Start recording")
        controls.accepted.connect(self.validate);controls.rejected.connect(self.reject);layout.addWidget(controls)
    def browse(self):
        path=W.QFileDialog.getExistingDirectory(self,"Recording destination",self.path.text())
        if path:self.path.setText(path)
    def validate(self):
        if not self.path.text().strip() or not self.consent.isChecked():
            W.QMessageBox.warning(self,"Recording","Choose a destination and confirm required participant consent.");return
        self.accept()
    def options(self):
        return Options(Path(self.path.text()).expanduser().resolve(),self.split.currentData(),face_interval=self.photos.currentData() if self.face_consent.isChecked() else 0)

class SavingDialog(W.QDialog):
    """Non-blocking modal finalization display; all data comes from recorder."""
    def __init__(self,parent):
        super().__init__(parent)
        self.setWindowTitle("MicroVision · Saving session")
        self.setWindowModality(Qt.WindowModal);self.setMinimumWidth(490)
        self.save_finished=False
        layout=W.QVBoxLayout(self);layout.setContentsMargins(24,22,24,20);layout.setSpacing(12)
        self.title=label("Saving research session","title");layout.addWidget(self.title)
        self.subtitle=label("Please do not close the software until saving is complete.","muted")
        self.subtitle.setWordWrap(True);layout.addWidget(self.subtitle)
        self.progress=W.QProgressBar();self.progress.setRange(0,0);self.progress.setTextVisible(False);self.progress.setFixedHeight(7);layout.addWidget(self.progress)
        self.rows={}
        for key,name in (("raw","Source video"),("csv","Time-series CSV"),("crop","Face crops")):
            row=W.QHBoxLayout();row.setSpacing(12)
            row.addWidget(label(name,"section"));row.addStretch(1)
            status=label("Waiting","muted");row.addWidget(status);layout.addLayout(row)
            detail=label("","muted");detail.setWordWrap(True);layout.addWidget(detail)
            self.rows[key]=(status,detail)
        self.summary=label("","muted");self.summary.setWordWrap(True);layout.addWidget(self.summary)
        actions=W.QHBoxLayout();actions.addStretch(1)
        self.folder=button("Open session folder",icon="folder");self.folder.clicked.connect(parent.show_folder);actions.addWidget(self.folder);self.folder.hide()
        self.done_button=button("Done","primary");self.done_button.clicked.connect(self.accept);self.done_button.setEnabled(False);actions.addWidget(self.done_button)
        layout.addLayout(actions)
    def refresh(self,state,elapsed,crop_enabled):
        mode=state.get("state");self.save_finished=mode in ("complete","error")
        success=mode=="complete" and state.get("message")=="Session saved"
        self.title.setText("Session saved" if success else "Review session" if self.save_finished else "Saving research session")
        self.subtitle.setText("All requested files have been finalized." if success else
                              "Check the result below and review the session folder." if self.save_finished else
                              "Please do not close the software until saving is complete.")
        self.progress.setVisible(not self.save_finished)
        raw=bool(state.get("raw_saved"));csv=bool(state.get("csv_saved") or state.get("csv_done"))
        crop=state.get("face_samples") is not None or state.get("crop_done")
        for key,complete,active,detail in (
            ("raw",raw,mode in ("stopping","saving"),f"{state.get('frames',0):,} source frames"+(f" · {state['remaining_events']:,} buffered events remaining" if mode=="stopping" and type(state.get("remaining_events")) is int else "")),
            ("csv",csv,mode=="exporting" or bool(state.get("csv_detail")),state.get("csv_detail") or (state.get("detail","") if mode=="exporting" else "")),
            ("crop",crop,mode=="sampling" or bool(state.get("crop_detail")),f"{state['face_samples']:,} crops saved" if state.get("face_samples") is not None else state.get("crop_detail") or (state.get("detail","") if mode=="sampling" else ""))):
            status,desc=self.rows[key];enabled=key!="crop" or crop_enabled
            status.setText("Not requested" if not enabled else "Saved" if complete else "Failed" if state.get(key+"_failed") else "Not completed" if self.save_finished else "Processing…" if active else "Waiting")
            status.setStyleSheet("color:#168675;font-weight:600;" if complete else "color:#65767c;")
            if complete and key=="csv":detail="Time-series logs saved"
            if complete and key=="crop" and state.get("face_samples") is None:detail="Face dataset saved"
            desc.setText(detail if enabled else "");desc.setVisible(bool(enabled and detail))
        self.summary.setText((state.get("message","") if self.save_finished else "Finalizing on this computer. Rendering is a separate task.")+("  ·  "+elapsed if elapsed else ""))
        self.done_button.setEnabled(self.save_finished);self.folder.setVisible(bool(self.save_finished and state.get("folder")))
    def reject(self):
        if self.save_finished:super().reject()
    def closeEvent(self,event):
        if not self.save_finished:event.ignore()
        else:super().closeEvent(event)

class Window(W.QMainWindow):
    def __init__(self,url,root):
        super().__init__();self.setWindowTitle("JR-CORE MicroVision v"+VERSION);self.resize(1360,820);self.setMinimumSize(820,580)
        self.root=root;self.client=None;self.pair_job=None;self.receiver=None;self.renderer=None;self.recorder=None
        self.last_render_seq=-1;self.last_painted=None;self.frame=None;self.status={};self.cards_at=0.;self.had_live_link=False
        self.fs_dialog=None;self.fs_video=None;self._session_notice_key=None;self._feedback_dismissed=None;self._feedback_tone=None;self.saving_dialog=None;self._saving_dialog_for=None
        self.safe_shutdown=False;self.shutdown_waiting=False;self.shutdown_job=None;self.camera_controls=False;self.camera_dialog=None;self.analysis_dialog=None;self.audio_dialog=None
        self.traffic=None;self.traffic_pulses={k:TrafficPulse() for k in ("tx","rx")};self.traffic_lamps={};self.traffic_on={};self.net_sample_key=None;self.net_sample_at=0.
        self.presented=deque(maxlen=120);self.render_times=deque(maxlen=120);self.closing=False
        self.cpu_clock=(time.monotonic(),time.process_time())
        try:
            import psutil
            self.process=psutil.Process()
        except ImportError:self.process=None
        content=W.QWidget();content.setObjectName("content")
        self.setCentralWidget(content);self.content=content
        body=W.QVBoxLayout(content);body.setContentsMargins(12,9,12,6);body.setSpacing(7)
        # The brand remains the native window/taskbar icon, not a dashboard row.
        self.setWindowIcon(brand.app_icon())
        panel=surface();self.header_controls=panel
        self.header_grid=W.QGridLayout(panel);self.header_grid.setContentsMargins(8,5,8,5);self.header_grid.setSpacing(6)
        self.header_grid.setColumnStretch(0,0);self.header_grid.setColumnStretch(1,1);self.header_mode=None
        self.connection_group=W.QWidget();bar=W.QHBoxLayout(self.connection_group)
        bar.setContentsMargins(0,0,0,0);bar.setSpacing(6)
        self.connection=label("DISCONNECTED");bar.addWidget(self.connection)
        for direction in ("tx","rx"):
            lamp=W.QLabel(direction.upper());lamp.setAlignment(Qt.AlignCenter);lamp.setFixedSize(27,20)
            lamp.setAccessibleName(direction.upper()+" activity indicator")
            lamp.setToolTip(("HTTP request transmitted by desktop" if direction=="tx" else "HTTP response received by desktop")+" · application activity")
            lamp.setStyleSheet(self.traffic_style(direction,False))
            bar.addWidget(lamp);self.traffic_lamps[direction]=lamp;self.traffic_on[direction]=False
        self.net_group=W.QWidget();net_layout=W.QVBoxLayout(self.net_group)
        net_layout.setContentsMargins(3,0,3,0);net_layout.setSpacing(0)
        net_layout.addWidget(label("NET TRAFFIC","group"))
        self.net_rate=label("—","metric");self.net_rate.setAccessibleName("Ethernet traffic throughput")
        self.net_rate.setMinimumWidth(91);net_layout.addWidget(self.net_rate);bar.addWidget(self.net_group)
        self.set_net_rate("—","No fresh Ethernet telemetry.")
        self.address=W.QLineEdit(url);self.address.setPlaceholderText("jrcore-edgeAI address");self.address.setFixedWidth(205)
        self.pin=W.QLineEdit();self.pin.setEchoMode(W.QLineEdit.Password);self.pin.setMaxLength(6)
        self.pin.setPlaceholderText("6-digit PIN");self.pin.setFixedWidth(104);self.pin.setValidator(G.QRegularExpressionValidator(C.QRegularExpression("[0-9]{6}"),self.pin))
        self.connect=button("Connect","primary",icon="link");self.connect.clicked.connect(self.toggle_connect);self.pin.returnPressed.connect(self.toggle_connect)
        bar.addWidget(self.address);bar.addWidget(self.pin);bar.addWidget(self.connect)
        self.device_hint=label("","muted");self.device_hint.hide();bar.addWidget(self.device_hint)
        self.actions_group=W.QWidget();actions=W.QHBoxLayout(self.actions_group);actions.setContentsMargins(0,0,0,0);actions.setSpacing(6)
        self.session_label=ElideLabel("No active session");actions.addWidget(self.session_label,1)
        self.rec=button("Start recording","primary",icon="record");self.rec.clicked.connect(self.record_start);self.rec.setEnabled(False)
        self.stop_rec=button("Stop","danger",icon="stop");self.stop_rec.clicked.connect(self.record_stop);self.stop_rec.setEnabled(False)
        self.power=button("jrcore-edgeAI Shutdown","power",icon="power");self.power.clicked.connect(self.request_shutdown);self.power.setEnabled(False)
        self.power.setToolTip("Pair with a shutdown-enabled jrcore-edgeAI first.")
        actions.addWidget(self.rec);actions.addWidget(self.stop_rec)
        self.analysis_button=button("Analysis && Render",icon="analysis");self.analysis_button.clicked.connect(self.open_analysis);actions.addWidget(self.analysis_button)
        self.analysis_button.setToolTip("Analyze a saved project offline; no device connection needed.")
        self.header_grid.addWidget(self.connection_group,0,0);self.header_grid.addWidget(self.actions_group,0,1)
        body.addWidget(panel)
        # Non-modal, compact feedback appears only for finalization or results.
        self.session_feedback=W.QFrame();self.session_feedback.setObjectName("sessionFeedback")
        feedback=W.QHBoxLayout(self.session_feedback);feedback.setContentsMargins(9,5,9,5);feedback.setSpacing(9)
        self.feedback_title=label("");self.feedback_title.setAccessibleName("Session status");feedback.addWidget(self.feedback_title)
        self.feedback_detail=ElideLabel("");feedback.addWidget(self.feedback_detail,1)
        self.feedback_elapsed=label("","muted");feedback.addWidget(self.feedback_elapsed)
        self.feedback_progress=W.QProgressBar();self.feedback_progress.setRange(0,0);self.feedback_progress.setTextVisible(False)
        self.feedback_progress.setFixedSize(72,7);self.feedback_progress.setAccessibleName("Finalization in progress")
        self.feedback_progress.setStyleSheet("QProgressBar {background:#e1e8e5;border:0;border-radius:3px;} QProgressBar::chunk {background:#168675;border-radius:3px;}")
        feedback.addWidget(self.feedback_progress)
        self.open_folder=button("Open session folder",icon="folder");self.open_folder.clicked.connect(self.show_folder);feedback.addWidget(self.open_folder)
        self.dismiss_feedback=button("×");self.dismiss_feedback.setFixedWidth(29);self.dismiss_feedback.setToolTip("Dismiss session notification")
        self.dismiss_feedback.setAccessibleName("Dismiss session notification");self.dismiss_feedback.clicked.connect(self.dismiss_session_feedback);feedback.addWidget(self.dismiss_feedback)
        self.session_feedback.hide();body.addWidget(self.session_feedback)
        # Slim inline jrcore-edgeAI and desktop metrics.
        metrics=surface();self.metrics_layout=W.QGridLayout(metrics)
        self.metrics_layout.setColumnStretch(0,0);self.metrics_layout.setColumnStretch(1,1)
        self.metrics_layout.setContentsMargins(8,5,8,5);self.metrics_layout.setHorizontalSpacing(18);self.metrics_layout.setVerticalSpacing(3)
        self.metrics={};self.metric_groups=[]
        for group,items in (("jrcore-edgeAI",(("capture","Capture"),("ai","AI"),("temp","Temp"),("ram","RAM"))),
                            ("DESKTOP",(("display","Display"),("latency","P95 compose"),("local_cpu","CPU"),("local_ram","RAM")))):
            g=W.QWidget();line=W.QHBoxLayout(g);line.setContentsMargins(0,0,0,0);line.setSpacing(6)
            line.addWidget(label(group,"group"))
            for k,title in items:
                line.addSpacing(4);line.addWidget(label(title,"muted"))
                v=label("—","metric");line.addWidget(v);self.metrics[k]=v
            line.addStretch(1);self.metric_groups.append(g)
        self.metrics_layout.addWidget(self.metric_groups[0],0,0);self.metrics_layout.addWidget(self.metric_groups[1],0,1)
        self.metric_mode=None;body.addWidget(metrics)
        # Adjustable wide workspace, turns into a vertical workspace on narrow screens.
        self.splitter=W.QSplitter(Qt.Horizontal);self.splitter.setChildrenCollapsible(False);self.splitter.setHandleWidth(5)
        self.camera_panel=W.QWidget();camera=W.QVBoxLayout(self.camera_panel);camera.setContentsMargins(0,0,0,0);camera.setSpacing(5)
        tool=W.QHBoxLayout();tool.setSpacing(8);self.layers={}
        self.overlay_group=W.QFrame();self.overlay_group.setObjectName("overlayGroup")
        overlays=W.QHBoxLayout(self.overlay_group);overlays.setContentsMargins(3,2,3,2);overlays.setSpacing(3)
        for k,name,on,hint in (("pose","Pose",True,"Body skeleton"),("face","Face",True,"Face detection and geometry"),("mesh","Mesh",True,"Dense facial landmarks"),("head","Head",True,"Estimated head pose axes"),("heat","Heatmap",False,"Image-space motion heatmap")):
            b=button(name,check=True,icon=k);b.setToolTip(hint);b.setAccessibleName(hint);b.setChecked(on);b.toggled.connect(self.apply_layers);overlays.addWidget(b);self.layers[k]=b
        tool.addWidget(self.overlay_group);tool.addStretch(1)
        self.camera_tools=W.QFrame();self.camera_tools.setObjectName("cameraTools")
        tools=W.QHBoxLayout(self.camera_tools);tools.setContentsMargins(0,0,0,0);tools.setSpacing(4)
        self.full=button("",icon="full");self.full.setAccessibleName("Fullscreen");self.full.setToolTip("Fullscreen");self.full.clicked.connect(self.toggle_fullscreen);tools.addWidget(self.full)
        self.camera_settings=button("Camera settings",icon="camera");self.camera_settings.setAccessibleName("Camera settings");self.camera_settings.clicked.connect(self.open_camera_settings);self.camera_settings.setEnabled(False);tools.addWidget(self.camera_settings)
        self.audio_settings=button("Audio settings",icon="camera");self.audio_settings.setAccessibleName("Audio settings");self.audio_settings.setToolTip("Audio source, gain and capture controls");self.audio_settings.clicked.connect(self.open_audio_settings);tools.addWidget(self.audio_settings)
        tool.addWidget(self.camera_tools);camera.addLayout(tool)
        self.video_stack=W.QWidget();self.video_stack.setStyleSheet("QWidget#videoStack {background:#101b20;}");self.video_stack.setObjectName("videoStack")
        stack=W.QVBoxLayout(self.video_stack);stack.setContentsMargins(0,0,0,0);stack.setSpacing(0)
        self.video=VideoWidget(self.painted);stack.addWidget(self.video,1)
        self.audio_panel=AudioPanel();stack.addWidget(self.audio_panel)
        camera.addWidget(self.video_stack,1)
        self.frame_info=ElideLabel("No live frame");camera.addWidget(self.frame_info)
        self.face_panel=W.QWidget();faces_layout=W.QVBoxLayout(self.face_panel);faces_layout.setContentsMargins(4,0,0,0);faces_layout.setSpacing(5)
        row=W.QHBoxLayout();row.addWidget(label("Face activity","section"));row.addStretch();self.face_count=label("0 detected","muted");row.addWidget(self.face_count);faces_layout.addLayout(row)
        self.face_scroll=W.QScrollArea();self.face_scroll.setWidgetResizable(True);self.face_scroll.setAlignment(Qt.AlignTop|Qt.AlignLeft)
        self.face_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff);self.faces=FacesWidget();self.face_scroll.setWidget(self.faces)
        faces_layout.addWidget(self.face_scroll,1)
        note=label("Temporary track IDs · experimental scores, not emotion or engagement.","muted")
        note.setWordWrap(True);faces_layout.addWidget(note)
        self.splitter.addWidget(self.camera_panel);self.splitter.addWidget(self.face_panel)
        self.splitter.setStretchFactor(0,3);self.splitter.setStretchFactor(1,1);body.addWidget(self.splitter,1)
        self._split_mode=None;self._split_manual=False;self._resize_pending=False
        self.splitter.splitterMoved.connect(self.splitter_moved)
        # A single status line replaces the separate long session-path row.
        self.notice=ElideLabel("Enter the 6-digit PIN shown on jrcore-edgeAI.")
        footer=W.QHBoxLayout();footer.setSpacing(6);footer.addWidget(self.notice,1);footer.addSpacing(12);footer.addWidget(self.power)
        body.addLayout(footer)
        self.timer=C.QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(33)
        self.last_metrics=0.
        self.setStyleSheet(STYLE)
        C.QTimer.singleShot(0,self.relayout)
    def splitter_moved(self,*_):
        self._split_manual=True
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"splitter") and not self._resize_pending:
            self._resize_pending=True;C.QTimer.singleShot(0,self.relayout)
    def relayout(self):
        self._resize_pending=False
        wide=self.width()>=max(960,self.overlay_group.sizeHint().width()+self.camera_tools.sizeHint().width()+350)
        mode=0 if self.width()>=1180 and self.width()>=self.connection_group.sizeHint().width()+self.actions_group.minimumSizeHint().width()+44 else 1
        if mode!=self.header_mode:
            self.header_mode=mode
            self.header_grid.removeWidget(self.connection_group);self.header_grid.removeWidget(self.actions_group)
            if mode==0:
                self.header_grid.addWidget(self.connection_group,0,0)
                self.header_grid.addWidget(self.actions_group,0,1)
            else:
                self.header_grid.addWidget(self.connection_group,0,0,1,2)
                self.header_grid.addWidget(self.actions_group,1,0,1,2)
        if mode!=self.metric_mode:
            self.metric_mode=mode
            self.metrics_layout.removeWidget(self.metric_groups[0]);self.metrics_layout.removeWidget(self.metric_groups[1])
            if mode==0:
                self.metrics_layout.addWidget(self.metric_groups[0],0,0)
                self.metrics_layout.addWidget(self.metric_groups[1],0,1)
            else:
                self.metrics_layout.addWidget(self.metric_groups[0],0,0,1,2)
                self.metrics_layout.addWidget(self.metric_groups[1],1,0,1,2)
        if wide!=self._split_mode:
            self._split_mode=wide;self._split_manual=False
            self.splitter.setOrientation(Qt.Horizontal if wide else Qt.Vertical)
            self.camera_panel.setMinimumSize(max(480,self.overlay_group.sizeHint().width()+self.camera_tools.sizeHint().width()+12) if wide else 0,180)
            self.face_panel.setMinimumSize(300 if wide else 0,140)
        if not self._split_manual:
            if wide:
                total=max(800,self.width()-29)
                # Reserve a usable card column; favor 16:9 with minimal bars.
                desired=round(max(280,self.splitter.height()-50-self.audio_panel.height()-5)*16/9)
                left=max(480,min(total-320,desired,round(total*.72)))
                self.splitter.setSizes([left,total-left])
            else:
                total=max(320,self.splitter.height()-5)
                top=max(180,min(total-140,round(total*.58)))
                self.splitter.setSizes([top,total-top])
    def toggle_fullscreen(self):
        if self.fs_dialog:
            self.fs_dialog.close();return
        dialog=FullscreenDialog(self,self.painted,self.frame)
        self.fs_dialog=dialog;self.fs_video=dialog.video
        self.fs_video.set_link_state(self.video.link_state)
        def closed(*_):
            self.fs_dialog=None;self.fs_video=None;dialog.deleteLater()
        dialog.finished.connect(closed);dialog.showFullScreen()
    def set_video_link_state(self,state):
        self.video.set_link_state(state)
        if self.fs_video:self.fs_video.set_link_state(state)
    def update_video_link_state(self,live,health=None):
        if live:
            self.had_live_link=True;state="live"
        elif self.pair_job:state="connecting"
        elif self.client:
            if health and health[0]=="auth":state="auth"
            else:state="reconnecting" if self.had_live_link else "connecting"
        elif self.connection.text()=="POWEROFF QUEUED":state="shutdown"
        elif self.connection.text()=="CHECK DEVICE":state="check"
        else:state="waiting"
        self.set_video_link_state(state)
    def apply_layers(self,*_):
        if self.renderer and len(self.layers)==5:self.renderer.configure(Layers(**{k:b.isChecked() for k,b in self.layers.items()}))
    def toggle_connect(self):
        if self.shutdown_waiting or self.shutdown_job:return
        if self.client:
            if self.recorder and self.recorder.thread.is_alive():
                self.notice.setText("Finish the recording before disconnecting.");return
            self.disconnect();return
        if self.pair_job:return
        pin=self.pin.text()
        if len(pin)!=6 or not pin.isascii() or not pin.isdigit():self.notice.setText("Enter a six-digit numeric PIN.");return
        self.traffic=TrafficActivity();self.traffic_pulses={k:TrafficPulse() for k in ("tx","rx")}
        self.pair_job=PairAttempt(self.address.text().strip(),pin,self.traffic.mark);self.connect.setEnabled(False)
        self.pin.clear();self.notice.setText("Connecting to jrcore-edgeAI…");self.set_video_link_state("connecting")
    def connected(self,client,safe_shutdown=False,camera_controls=False):
        self.safe_shutdown=safe_shutdown;self.camera_controls=camera_controls;self.had_live_link=False
        self.set_video_link_state("connecting")
        self.client=client;self.receiver=Receiver(client);self.renderer=RenderWorker(self.receiver)
        self.apply_layers();self.last_render_seq=-1;self.last_painted=None;self.presented.clear();self.render_times.clear()
        self.address.hide();self.pin.hide();self.device_hint.setText(client.url.replace("http://",""));self.device_hint.show();self.connect.setText("Disconnect");self.notice.setText("Direct Ethernet connection. Ready to observe.")
    def disconnect(self):
        if self.renderer:self.renderer.close()
        if self.receiver:self.receiver.close()
        self.safe_shutdown=False;self.camera_controls=False;self.camera_settings.setEnabled(False);self.power.setEnabled(False);self.traffic=None;self.update_traffic(time.monotonic());self.net_sample_key=None;self.net_sample_at=0.;self.set_net_rate("—","No fresh Ethernet telemetry.")
        self.client=None;self.receiver=None;self.renderer=None;self.frame=None;self.status={};self.video.set_frame(None);self.faces.update_data(None,{});self.audio_panel.set_snapshot(None)
        if self.fs_video:self.fs_video.set_frame(None)
        self.had_live_link=False;self.set_video_link_state("waiting")
        self.face_count.setText("0 detected");self.frame_info.setText("No live frame")
        self.address.show();self.pin.show();self.device_hint.hide();self.connect.setText("Connect");self.connection.setText("DISCONNECTED");self.connection.setStyleSheet("")
        self.rec.setEnabled(False);self.notice.setText("Disconnected. Enter the jrcore-edgeAI PIN to reconnect.")
        for v in self.metrics.values():v.setText("—")
    def camera_snapshot(self):
        if self.receiver:
            _,s=self.receiver.status.get()
            if s and time.monotonic()-s[1]<3:return s[0].get("camera")
        return None
    def open_camera_settings(self):
        if not self.client or not self.camera_controls or self.camera_dialog or self.shutdown_waiting or self.shutdown_job or (self.recorder and self.recorder.thread.is_alive()):return
        dialog=CameraDialog(self,self.client,self.camera_snapshot);self.camera_dialog=dialog
        try:run_dialog(dialog)
        finally:self.camera_dialog=None;dialog.deleteLater()
    def open_audio_settings(self):
        if self.audio_dialog or self.camera_dialog or self.analysis_dialog or self.shutdown_waiting or self.shutdown_job or self.closing:return
        dialog=AudioSettingsDialog(self,self.audio_panel.snapshot);self.audio_dialog=dialog
        try:run_dialog(dialog)
        finally:self.audio_dialog=None;dialog.deleteLater()
    def open_analysis(self):
        if self.analysis_dialog or self.camera_dialog or self.shutdown_waiting or self.shutdown_job or self.closing or (self.recorder and self.recorder.thread.is_alive()):return
        selected=self.recorder.snapshot().get("folder") if self.recorder else None
        dialog=AnalysisDialog(self,self.root,selected);self.analysis_dialog=dialog
        try:run_dialog(dialog)
        finally:self.analysis_dialog=None;dialog.deleteLater()
    def record_start(self):
        if not self.client or self.camera_dialog or self.analysis_dialog or self.shutdown_waiting or self.shutdown_job or (self.recorder and self.recorder.thread.is_alive()):return
        d=RecordingDialog(self,self.root)
        if run_dialog(d)!=W.QDialog.Accepted:return
        o=d.options();self.root=o.root
        self.recorder=Recorder(self.client,o);self._session_notice_key=None;self._feedback_dismissed=None
        self.session_feedback.hide();self.notice.setText("Starting session…")
    def request_shutdown(self):
        if not self.client or not self.safe_shutdown or self.shutdown_waiting or self.shutdown_job or self.closing:return
        busy=bool(self.recorder and self.recorder.thread.is_alive())
        text=("Finish and save the active recording, then power off the jrcore-edgeAI device?" if busy else
              "Power off the jrcore-edgeAI device? The camera and live stream will stop.")
        answer=W.QMessageBox.question(self,"jrcore-edgeAI Shutdown",text+"\n\nMicroVision stays open on this laptop. Disconnecting or closing MicroVision does not shut down jrcore-edgeAI.",
            W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)
        if answer!=W.QMessageBox.Yes:return
        self.shutdown_waiting=True
        self.rec.setEnabled(False);self.connect.setEnabled(False);self.power.setEnabled(False)
        if busy:
            self.record_stop();self.notice.setText("Finalizing session before jrcore-edgeAI Shutdown…")
        else:self.start_shutdown_request()
    def start_shutdown_request(self):
        self.shutdown_waiting=False
        self.shutdown_job=ShutdownAttempt(self.client)
        self.notice.setText("Requesting authenticated jrcore-edgeAI Shutdown…")
    def poll_shutdown(self,busy):
        if self.shutdown_waiting and not busy:
            state=self.recorder.snapshot() if self.recorder else {}
            if state.get("state")!="complete" or state.get("message")!="Session saved":
                self.shutdown_waiting=False
                self.notice.setText("jrcore-edgeAI Shutdown cancelled: review the recording result before requesting again.")
            else:self.start_shutdown_request()
        if self.shutdown_job:
            _,result=self.shutdown_job.result.get()
            if result is not None:
                self.shutdown_job=None
                if result.accepted or result.uncertain:
                    self.disconnect()
                    self.connection.setText("POWEROFF QUEUED" if result.accepted else "CHECK DEVICE")
                    self.connection.setStyleSheet("color:#a66d37;font-weight:700")
                self.notice.setText(result.message)
    def show_folder(self):
        if self.recorder:
            folder=self.recorder.snapshot().get("folder")
            if folder and Path(folder).is_dir():G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(folder))
    def record_stop(self):
        if self.recorder:
            self.recorder.stop_recording()
            self.stop_rec.setEnabled(False);self.rec.setEnabled(False)
            state=self.recorder.snapshot()
            if isinstance(state,dict):self.update_session_feedback(state,time.monotonic())
    def dismiss_session_feedback(self):
        self._feedback_dismissed=self.recorder;self.session_feedback.hide()
    def update_session_feedback(self,state,now):
        mode=state.get("state")
        finalizing=mode in FINALIZING
        terminal=mode in ("complete","error")
        self.rec.setText("Saving…" if finalizing else "Start recording")
        if not (finalizing or terminal) or (terminal and self._feedback_dismissed is self.recorder and self.recorder is not None):
            self.session_feedback.hide();return
        frames=state.get("frames",0)
        detail=state.get("detail") or ""
        tone="working"
        if finalizing:
            title={"stopping":"Finishing recording…","saving":"Saving source files…","exporting":"Exporting log CSV…",
                   "sampling":"Exporting face crops…","rendering":"Rendering annotated MP4…"}[mode]
            if mode=="stopping":
                remaining=state.get("remaining_events")
                detail=(f"{remaining:,} buffered events remaining" if type(remaining) is int else detail or "Receiving final buffered data")
            elif mode=="saving":detail="Closing video files, saving session index and releasing recorder"
            elif mode in ("exporting","sampling","rendering"):
                prefix=("Source video and CSV saved" if state.get("raw_saved") and state.get("csv_saved") else
                        "Source video saved" if state.get("raw_saved") else "CSV logs saved" if state.get("csv_saved") else "")
                detail=" · ".join(filter(None,(prefix,state.get("csv_detail" if mode=="exporting" else "crop_detail") or detail)))
        elif mode=="complete":
            success=state.get("message")=="Session saved"
            tone="success" if success else "warning"
            title="Session saved" if success else "Session saved with warnings"
            detail=f"{frames:,} source frames"
            if state.get("csv_saved"):detail+=" · CSV logs saved"
            if state.get("face_samples") is not None:detail+=f" · {state['face_samples']:,} face crops"
            if state.get("render_saved"):detail+=" · annotated MP4 export finished"
            if not success:detail=state.get("message") or "Review session files"
        else:
            tone="error"
            title="Export failed" if state.get("raw_saved") or state.get("csv_saved") else "Recording failed"
            prefix=("Source video and CSV saved; " if state.get("raw_saved") and state.get("csv_saved") else
                    "Source archive saved; " if state.get("raw_saved") else "CSV logs saved; " if state.get("csv_saved") else "")
            detail=prefix+(state.get("message") or "Review session files")
        if tone!=self._feedback_tone:
            self._feedback_tone=tone
            bg,border,fg={"working":("#f1f6f4","#cbded7","#126b5a"),"success":("#e9f7ef","#bcdeca","#146d47"),
                          "warning":("#fff5e5","#edcf9e","#946220"),"error":("#fff0ed","#e8c3bd","#a84940")}[tone]
            self.session_feedback.setStyleSheet(f"QFrame#sessionFeedback {{background:{bg};border:1px solid {border};border-radius:8px;}}")
            self.feedback_title.setStyleSheet(f"color:{fg};font-size:13px;font-weight:700;")
        if self.feedback_title.text()!=title:self.feedback_title.setText(title)
        self.feedback_detail.setText(detail)
        folder=state.get("folder")
        if terminal and folder:self.feedback_detail.setToolTip(detail+"\n"+folder)
        started=state.get("finalize_started_s")
        end=state.get("finalize_finished_s",now) if terminal else now
        elapsed=max(0,int(end-started)) if isinstance(started,(int,float)) else 0
        elapsed_text=f"{elapsed//60:02d}:{elapsed%60:02d}" if isinstance(started,(int,float)) else ""
        if self.feedback_elapsed.text()!=elapsed_text:self.feedback_elapsed.setText(elapsed_text)
        self.feedback_progress.setVisible(finalizing)
        self.open_folder.setVisible(bool(terminal and folder));self.dismiss_feedback.setVisible(terminal)
        self.session_feedback.show()
        if self.recorder and (finalizing or terminal):
            if self._saving_dialog_for is not self.recorder:
                if self.saving_dialog:self.saving_dialog.deleteLater()
                if self.fs_dialog:self.fs_dialog.close()
                self.saving_dialog=SavingDialog(self);self._saving_dialog_for=self.recorder
                self.saving_dialog.refresh(state,elapsed_text,bool(self.recorder.options.face_interval))
                self.saving_dialog.show()
            else:self.saving_dialog.refresh(state,elapsed_text,bool(self.recorder.options.face_interval))
    def painted(self,frame):
        # Count actual unique displayed frame IDs, not paint events or timer ticks.
        pkt=frame.decoded.packet;key=(pkt.frame_id,pkt.sensor_ns)
        if key!=self.last_painted:
            self.last_painted=key;self.presented.append(time.monotonic());self.render_times.append(frame.render_ms)
    @staticmethod
    def traffic_style(direction,on):
        if on:
            fg,bg,border=("#5c3700","#ffd68a","#dda838") if direction=="tx" else ("#ffffff","#168675","#127464")
        else:fg,bg,border="#7c898c","#eef2f1","#d7e0de"
        return f"color:{fg};background:{bg};border:1px solid {border};border-radius:4px;font-size:10px;font-weight:700;"
    def set_net_rate(self,value,tip):
        if self.net_rate.text()!=value:self.net_rate.setText(value)
        if self.net_group.toolTip()!=tip:
            self.net_group.setToolTip(tip);self.net_rate.setToolTip(tip)
    def update_net_rate(self,s,now):
        # Received status must be fresh AND reflect a newly sampled server value.
        if s and 0<=now-s[1]<3:
            key=s[0].get("sample_monotonic_s")
            if key!=self.net_sample_key:
                self.net_sample_key=key;self.net_sample_at=now
            if key is not None and now-self.net_sample_at<3:
                self.set_net_rate(*ethernet_display(s[0]));return
        self.set_net_rate("—","No fresh Ethernet telemetry.")
    def update_traffic(self,now):
        events=self.traffic.snapshot() if self.traffic else {}
        for k,pulse in self.traffic_pulses.items():
            on=pulse.update(events[k],now) if k in events else False
            if on!=self.traffic_on[k]:
                self.traffic_lamps[k].setStyleSheet(self.traffic_style(k,on))
                self.traffic_on[k]=on
    def tick(self):
        now=time.monotonic()
        self.update_traffic(now)
        if self.pair_job:
            _,result=self.pair_job.result.get()
            if result:
                self.pair_job=None;self.connect.setEnabled(True)
                if result.client:self.connected(result.client,result.safe_shutdown,result.camera_controls)
                else:self.notice.setText(result.error);self.traffic=None
        live=False;h=None
        if self.receiver and self.renderer:
            _,h=self.receiver.health.get();_,s=self.receiver.status.get()
            if s:self.status=s[0]
            audio_feed=getattr(self.receiver,"audio",None)
            if audio_feed is not None:
                _,audio_sample=audio_feed.get()
                self.audio_panel.set_snapshot(audio_sample[0] if audio_sample and now-audio_sample[1]<.8 else None)
            seq,frame=self.renderer.output.get()
            live=bool(frame and now-frame.decoded.packet.received_at<2.5 and h and h[0]=="live")
            if live and (seq!=self.last_render_seq or self.frame is None):
                self.last_render_seq=seq;self.frame=frame;self.video.set_frame(frame)
                if self.fs_video:self.fs_video.set_frame(frame)
            if not live and self.frame:
                self.frame=None;self.video.set_frame(None);self.faces.update_data(None,{});self.face_count.setText("0 detected")
                if self.fs_video:self.fs_video.set_frame(None)
            connection_text="LAN LIVE" if live else ("PAIR AGAIN" if h and h[0]=="auth" else "CONNECTING")
            if self.connection.text()!=connection_text:
                self.connection.setText(connection_text)
                self.connection.setStyleSheet("color:#168675;font-weight:700" if live else "color:#a66d37")
            if now-self.cards_at>=.33:
                self.faces.update_data(self.frame,self.status if s and now-s[1]<3 else {})
                self.face_count.setText(f"{len(self.faces.faces)} detected");self.cards_at=now
                if self.frame:
                    pkt=self.frame.decoded.packet;a=pkt.analysis or {}
                    self.frame_info.setText(f"FRAME #{pkt.frame_id}   ·   {self.frame.image.width()} × {self.frame.image.height()}   ·   {len(a.get('poses') or [])} pose   /   {len(a.get('faces') or [])} face   ·   "+("MATCHED" if pkt.analysis else "CLEAN") + ("  ·  MOTION" if self.frame.heat_applied else ""))
                else:self.frame_info.setText(h[1] if h else "Connecting…")
            if now-self.last_metrics>=1:
                self.last_metrics=now;st=self.status.get("stages",{}) or {};sysm=self.status.get("system",{}) or {}
                self.update_net_rate(s,now)
                old_t,old_cpu=self.cpu_clock;current_cpu=time.process_time()
                cpu=100*(current_cpu-old_cpu)/max(.001,now-old_t)/max(1,os.cpu_count() or 1)
                self.cpu_clock=(now,current_cpu)
                try:rss=self.process.memory_info().rss/1024**2 if self.process else None
                except OSError:rss=None
                self.metrics["local_cpu"].setText(fmt(cpu,"%"));self.metrics["local_ram"].setText(fmt(rss," MiB",0))
                recent=[t for t in self.presented if now-t<=2.0]
                fps=(len(recent)-1)/(recent[-1]-recent[0]) if len(recent)>1 and live else None
                ordered=sorted(self.render_times);p95=ordered[min(len(ordered)-1,int(.95*len(ordered)))] if ordered and live else None
                fresh=s and now-s[1]<3
                for k,v in (("capture",fmt(st.get("capture",{}).get("fps_sustained")," fps") if fresh else "—"),("ai",fmt(st.get("hailo",{}).get("fps_sustained")," fps") if fresh else "—"),("display",fmt(fps," fps")),("latency",fmt(p95," ms")),("temp",fmt(sysm.get("temperature_c")," °C") if fresh else "—"),("ram",fmt(sysm.get("ram_used_mib")," MiB",0) if fresh else "—")):
                    self.metrics[k].setText(v)
        self.update_video_link_state(live,h)
        busy=bool(self.recorder and self.recorder.thread.is_alive())
        pending=self.shutdown_waiting or self.shutdown_job is not None
        camera_open=self.camera_dialog is not None or self.analysis_dialog is not None or self.audio_dialog is not None
        self.audio_settings.setEnabled(not pending and not self.closing and not camera_open)
        self.analysis_button.setEnabled(not busy and not pending and not self.closing and not camera_open)
        self.camera_settings.setEnabled(bool(live and self.camera_controls and not busy and not pending and not camera_open))
        self.camera_settings.setToolTip("Adjust live image before recording." if self.camera_controls else "Requires jrcore-edgeAI v0.6.3.")
        self.rec.setEnabled(bool(live and not busy and not self.closing and not pending and not camera_open));self.connect.setEnabled(not busy and not self.pair_job and not self.closing and not pending and not camera_open)
        self.power.setEnabled(bool(live and self.safe_shutdown and not pending and not self.closing and not camera_open))
        self.power.setToolTip("Safely power off the jrcore-edgeAI device after finalizing any recording. MicroVision stays open." if self.safe_shutdown else "Requires jrcore-edgeAI v0.6.1 with --safe-shutdown.")

        if self.recorder:
            state=self.recorder.snapshot();mode=state.get("state")
            self.update_session_feedback(state,now)
            self.stop_rec.setEnabled(mode in ("starting","recording","reconnecting") and not self.closing and not pending)
            photos=state.get("face_samples")
            short={"stopping":"FINALIZING","saving":"SAVING","exporting":"EXPORTING CSV","sampling":"FACE CROPS","rendering":"RENDERING MP4",
                   "complete":"SAVED" if state.get("message")=="Session saved" else "CHECK SESSION","error":"ERROR"}.get(mode,str(mode).upper())
            self.session_label.setText(f"{short} · {state.get('frames',0)} source frames · {state.get('history_missing',0)} gaps"+(f" · {photos} crops" if photos is not None else ""))
            if mode=="recording":
                details=[state.get(k) for k in ("csv_detail","crop_detail") if state.get(k)]
                if details:self.session_label.setToolTip("Background export · "+" · ".join(details))
            notice_key=(mode,state.get("message"),state.get("folder"))
            if notice_key!=self._session_notice_key:
                self._session_notice_key=notice_key
                if mode in ("complete","error"):
                    self.notice.setText((state.get("message") or mode)+(f" · {photos} face crops"+(f" ({state['face_sample_note']})" if state.get("face_sample_note") else "") if photos is not None else "")+("  ·  "+state["folder"] if state.get("folder") else ""))
                elif mode in FINALIZING:
                    self.notice.setText("Finalizing session on this laptop. Please wait before starting another recording.")
        self.poll_shutdown(busy)
        if self.closing and not busy:
            if self.recorder and self.recorder.snapshot().get("message")!="Session saved":
                self.closing=False
            else:self.close()
    def closeEvent(self,event):
        if self.shutdown_waiting or self.shutdown_job or self.camera_dialog or self.analysis_dialog or self.audio_dialog:
            event.ignore();return
        if self.recorder and self.recorder.thread.is_alive():
            if not self.closing and self.recorder.snapshot().get("state") not in FINALIZING:
                answer=W.QMessageBox.question(self,"Close MicroVision","Finish this recording and close MicroVision?",W.QMessageBox.Yes|W.QMessageBox.No,W.QMessageBox.No)
                if answer==W.QMessageBox.Yes:
                    self.closing=True;self.record_stop();self.notice.setText("Finalizing recording before close…")
            event.ignore();return
        if self.fs_dialog:self.fs_dialog.close()
        if self.renderer:self.renderer.close()
        if self.receiver:self.receiver.close()
        event.accept()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--url",default="http://10.77.0.2:8000")
    p.add_argument("--root",type=Path,default=Path.home()/"JRMicroVision_Records")
    p.add_argument("--self-test",action="store_true");args=p.parse_args()
    if os.name=="nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("JRCORE.MicroVision.Desktop")
        except (AttributeError,OSError):pass
    app=W.QApplication(sys.argv[:1]);app.setApplicationName("JR-CORE MicroVision");app.setWindowIcon(brand.app_icon())
    win=Window(args.url,args.root)
    if args.self_test:
        assert win.video and win.faces and win.rec and win.pin and not win.windowIcon().isNull()
        if getattr(sys,"frozen",False):
            import PIL, psutil, imageio_ffmpeg
            from export_session import run_ffmpeg_quiet
            # Exercise the shipped binary rather than an FFmpeg on the runner PATH.
            ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe()).resolve()
            assert ffmpeg.is_file() and ffmpeg.is_relative_to(Path(sys._MEIPASS).resolve())
            run_ffmpeg_quiet([str(ffmpeg),"-version"])
        print("Qt native startup OK:",BINDING);win.close();return 0
    win.show();return run_app(app)
if __name__=="__main__":sys.exit(main())
