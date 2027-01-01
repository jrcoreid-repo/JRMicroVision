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
from network import PairAttempt, Receiver
from render import RenderWorker, Layers
from recording import Recorder, Options, ACTIVE, find_ffmpeg
from widgets import VideoWidget, FacesWidget, fmt

STYLE="""
QWidget { font-family: 'Segoe UI', 'DejaVu Sans'; font-size: 13px; color: #182a30; }
QMainWindow, QScrollArea, QWidget#content { background:#f4f7f6; }
QFrame#surface { background:white; border:1px solid #dbe3e2; border-radius:10px; }
QLabel#title { font-size:22px; font-weight:700; }
QLabel#muted { color:#65767c; font-size:11px; }
QLabel#metric { font-size:19px; color:#168675; font-weight:650; }
QLabel#section { font-size:17px; font-weight:650; }
QPushButton { border:1px solid #cddad7; border-radius:6px; background:white; padding:8px 13px; }
QPushButton:hover { background:#e9f5f1; border-color:#168675; }
QPushButton:checked { background:#dcefe9; border-color:#168675; color:#126b5a; }
QPushButton#primary { background:#168675; color:white; border-color:#168675; font-weight:600; }
QPushButton#danger { color:#ba4e49; }
QPushButton:disabled { color:#a1abaa; background:#e9edec; border-color:#dee5e4; }
QLineEdit,QComboBox,QSpinBox { border:1px solid #cddad7; border-radius:6px; background:white; padding:7px; }
QCheckBox { spacing:7px; }
QScrollArea { border:0; }
QScrollBar:vertical { width:10px; background:#e9eeed; }
QScrollBar::handle:vertical { background:#bacbc7; min-height:28px; border-radius:5px; }
"""
def label(value,name=None):
    w=W.QLabel(value)
    if name:w.setObjectName(name)
    return w
def button(value,name=None,check=False):
    w=W.QPushButton(value)
    if name:w.setObjectName(name)
    w.setCheckable(check)
    return w
def surface():
    frame=W.QFrame();frame.setObjectName("surface");return frame

class RecordingDialog(W.QDialog):
    def __init__(self,parent,root):
        super().__init__(parent);self.setWindowTitle("Start research session");self.setMinimumWidth(480)
        layout=W.QVBoxLayout(self);layout.setContentsMargins(20,20,20,20);layout.setSpacing(12)
        form=W.QFormLayout();rootrow=W.QHBoxLayout();self.path=W.QLineEdit(str(root));browse=button("Browse")
        browse.clicked.connect(self.browse);rootrow.addWidget(self.path,1);rootrow.addWidget(browse)
        form.addRow("Save folder",rootrow)
        self.split=W.QComboBox()
        for name,n in (("1 minute",60),("5 minutes",300),("10 minutes",600),("15 minutes",900)):self.split.addItem(name,n)
        self.split.setCurrentIndex(1);form.addRow("Segment every",self.split)
        self.display=W.QCheckBox("Save actual drawn preview (best effort)");self.display.setChecked(True)
        self.render=W.QCheckBox("Export additional MP4 after recording")
        try:import PIL;has_pillow=True
        except ImportError:has_pillow=False
        self.render.setEnabled(has_pillow and bool(find_ffmpeg()))
        self.photos=W.QComboBox()
        for name,n in (("Off",0),("5 sec",5),("10 sec",10),("30 sec",30),("60 sec",60)):self.photos.addItem(name,n)
        self.photos.setEnabled(has_pillow);form.addRow("Face photos",self.photos)
        layout.addLayout(form);layout.addWidget(self.display);layout.addWidget(self.render)
        self.consent=W.QCheckBox("Participants consented to research recording")
        self.face_consent=W.QCheckBox("Separate consent for interval face photos")
        self.face_consent.setEnabled(False);self.photos.currentIndexChanged.connect(lambda _:self.face_consent.setEnabled(bool(self.photos.currentData())))
        layout.addWidget(self.consent);layout.addWidget(self.face_consent)
        note=label("Files stay on this laptop. Model scores are experimental visual categories, not measurements of internal emotion or student performance.","muted");note.setWordWrap(True);layout.addWidget(note)
        controls=W.QDialogButtonBox(W.QDialogButtonBox.Ok|W.QDialogButtonBox.Cancel);controls.button(W.QDialogButtonBox.Ok).setText("Start recording")
        controls.accepted.connect(self.validate);controls.rejected.connect(self.reject);layout.addWidget(controls)
    def browse(self):
        path=W.QFileDialog.getExistingDirectory(self,"Recording destination",self.path.text())
        if path:self.path.setText(path)
    def validate(self):
        if not self.path.text().strip() or not self.consent.isChecked() or (self.photos.currentData() and not self.face_consent.isChecked()):
            W.QMessageBox.warning(self,"Recording","Choose a destination and confirm required participant consent.");return
        self.accept()
    def options(self):
        return Options(Path(self.path.text()).expanduser().resolve(),self.split.currentData(),self.display.isChecked(),self.render.isChecked(),self.photos.currentData())

class Window(W.QMainWindow):
    def __init__(self,url,root):
        super().__init__();self.setWindowTitle("JR-CORE MicroVision");self.resize(1280,900);self.setMinimumSize(820,580)
        self.root=root;self.client=None;self.pair_job=None;self.receiver=None;self.renderer=None;self.recorder=None
        self.last_render_seq=-1;self.last_painted=None;self.frame=None;self.status={};self.cards_at=0.
        self.fs_dialog=None;self.fs_video=None
        self.presented=deque(maxlen=120);self.render_times=deque(maxlen=120);self.closing=False
        self.cpu_clock=(time.monotonic(),time.process_time())
        try:
            import psutil
            self.process=psutil.Process()
        except ImportError:self.process=None
        self.scroll=W.QScrollArea();self.scroll.setWidgetResizable(True);content=W.QWidget();content.setObjectName("content")
        self.scroll.setWidget(content);self.setCentralWidget(self.scroll);self.content=content
        body=W.QVBoxLayout(content);body.setContentsMargins(24,20,24,20);body.setSpacing(12)
        # Header
        head=W.QHBoxLayout();name=W.QVBoxLayout();name.setSpacing(2)
        name.addWidget(label("JR-CORE MicroVision","title"));name.addWidget(label("Research instrument  /  Desktop v0.1.0","muted"))
        head.addLayout(name);head.addStretch();self.connection=label("DISCONNECTED");head.addWidget(self.connection)
        self.full=button("Fullscreen");self.full.clicked.connect(self.toggle_fullscreen);head.addWidget(self.full);body.addLayout(head)
        # Compact connection and session toolbar
        panel=surface();bar=W.QHBoxLayout(panel);bar.setContentsMargins(12,10,12,10);bar.setSpacing(8)
        self.address=W.QLineEdit(url);self.address.setPlaceholderText("Edge address");self.address.setMaximumWidth(220)
        self.pin=W.QLineEdit();self.pin.setEchoMode(W.QLineEdit.Password);self.pin.setMaxLength(6)
        self.pin.setPlaceholderText("6-digit PIN");self.pin.setMaximumWidth(110);self.pin.setValidator(G.QRegularExpressionValidator(C.QRegularExpression("[0-9]{6}"),self.pin))
        self.connect=button("Connect","primary");self.connect.clicked.connect(self.toggle_connect);self.pin.returnPressed.connect(self.toggle_connect)
        bar.addWidget(self.address);bar.addWidget(self.pin);bar.addWidget(self.connect)
        bar.addStretch();self.session_label=label("No active session","muted");bar.addWidget(self.session_label,1)
        self.rec=button("Start recording","primary");self.rec.clicked.connect(self.record_start);self.rec.setEnabled(False)
        self.stop_rec=button("Stop","danger");self.stop_rec.clicked.connect(self.record_stop);self.stop_rec.setEnabled(False)
        bar.addWidget(self.rec);bar.addWidget(self.stop_rec);body.addWidget(panel)
        self.notice=label("Enter the PIN displayed by Raspberry Pi.","muted");self.notice.setWordWrap(True)
        session_row=W.QHBoxLayout();session_row.addWidget(self.notice,1);self.open_folder=button("Open session folder");self.open_folder.hide();self.open_folder.clicked.connect(self.show_folder);session_row.addWidget(self.open_folder);body.addLayout(session_row)
        # Telemetry strip, 1-Hz update plus local metrics
        metrics=surface();layout=W.QHBoxLayout(metrics);layout.setContentsMargins(14,8,14,8);layout.setSpacing(18);self.metrics={}
        for k,title,sub in (("capture","Capture","Edge"),("ai","AI","Edge"),("display","Display","Desktop"),("latency","Compose","Desktop ms"),("temp","Temperature","Edge"),("ram","RAM","Edge")):
            column=W.QVBoxLayout();column.setSpacing(1);column.addWidget(label(title,"muted"));v=label("—","metric");column.addWidget(v);column.addWidget(label(sub,"muted"));layout.addLayout(column,1);self.metrics[k]=v
        body.addWidget(metrics)
        # Video and layer toolbar
        tool=W.QHBoxLayout();tool.addWidget(label("Live camera","section"));tool.addStretch();self.layers={}
        for k,name,on in (("pose","Pose",True),("face","Face",True),("mesh","Mesh",True),("heat","Motion heatmap",False)):
            b=button(name,check=True);b.setChecked(on);b.toggled.connect(self.apply_layers);tool.addWidget(b);self.layers[k]=b
        body.addLayout(tool);self.video=VideoWidget(self.painted)
        body.addWidget(self.video,0,Qt.AlignHCenter)
        self.frame_info=label("No live frame","muted");self.local_metrics=label("Desktop CPU — · RAM —","muted")
        frame_row=W.QHBoxLayout();frame_row.addWidget(self.frame_info,1);frame_row.addWidget(self.local_metrics);body.addLayout(frame_row)
        row=W.QHBoxLayout();row.addWidget(label("Face activity","section"));row.addStretch();self.face_count=label("0 detected","muted");row.addWidget(self.face_count);body.addLayout(row)
        self.faces=FacesWidget();body.addWidget(self.faces)
        note=label("Temporary track IDs · image-space motion · experimental visual-expression scores (not emotion or engagement).","muted");note.setWordWrap(True);body.addWidget(note);body.addStretch()
        self.timer=C.QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(33)
        self.last_metrics=0.
        self.setStyleSheet(STYLE)
    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,"video"):
            height=min(540,max(245,round(self.height()*.47)))
            width=min(1200,round(height*16/9),max(300,self.width()-65))
            # Source remains 16:9; vertical scroll handles face panels.
            self.video.setFixedWidth(width);self.video.setFixedHeight(round(width*9/16))
    def toggle_fullscreen(self):
        if self.fs_dialog:
            self.fs_dialog.close();return
        dialog=W.QDialog(self);dialog.setWindowTitle("MicroVision live video");dialog.setStyleSheet("QDialog {background:#101b20;}")
        layout=W.QVBoxLayout(dialog);layout.setContentsMargins(0,0,0,0);layout.setSpacing(0)
        exitbar=W.QHBoxLayout();exitbar.addStretch();end=button("Exit fullscreen · Esc");end.clicked.connect(dialog.close);exitbar.addWidget(end)
        layout.addLayout(exitbar)
        video=VideoWidget(self.painted);video.setMinimumSize(0,0);video.setMaximumSize(16777215,16777215)
        video.setSizePolicy(W.QSizePolicy.Expanding,W.QSizePolicy.Expanding);layout.addWidget(video,1);video.set_frame(self.frame)
        self.fs_dialog=dialog;self.fs_video=video
        def closed(*_):
            self.fs_dialog=None;self.fs_video=None;dialog.deleteLater()
        dialog.finished.connect(closed);dialog.showFullScreen()
    def apply_layers(self,*_):
        if self.renderer and len(self.layers)==4:self.renderer.configure(Layers(**{k:b.isChecked() for k,b in self.layers.items()}))
    def toggle_connect(self):
        if self.client:
            if self.recorder and self.recorder.thread.is_alive():
                self.notice.setText("Finish the recording before disconnecting.");return
            self.disconnect();return
        if self.pair_job:return
        pin=self.pin.text()
        if len(pin)!=6 or not pin.isascii() or not pin.isdigit():self.notice.setText("Enter a six-digit numeric PIN.");return
        self.pair_job=PairAttempt(self.address.text().strip(),pin);self.connect.setEnabled(False)
        self.pin.clear();self.notice.setText("Connecting to edge…")
    def connected(self,client):
        self.client=client;self.receiver=Receiver(client);self.renderer=RenderWorker(self.receiver)
        self.apply_layers();self.last_render_seq=-1;self.last_painted=None;self.presented.clear();self.render_times.clear()
        self.address.setEnabled(False);self.pin.setEnabled(False);self.connect.setText("Disconnect");self.notice.setText("Direct Ethernet connection. Ready to observe.")
    def disconnect(self):
        if self.renderer:self.renderer.close()
        if self.receiver:self.receiver.close()
        self.client=None;self.receiver=None;self.renderer=None;self.frame=None;self.status={};self.video.set_frame(None);self.faces.update_data(None,{})
        if self.fs_video:self.fs_video.set_frame(None)
        self.face_count.setText("0 detected");self.frame_info.setText("No live frame")
        self.address.setEnabled(True);self.pin.setEnabled(True);self.connect.setText("Connect");self.connection.setText("DISCONNECTED");self.connection.setStyleSheet("")
        self.rec.setEnabled(False);self.notice.setText("Disconnected. Enter the device PIN to reconnect.")
        for v in self.metrics.values():v.setText("—")
    def record_start(self):
        if not self.client or (self.recorder and self.recorder.thread.is_alive()):return
        d=RecordingDialog(self,self.root)
        if run_dialog(d)!=W.QDialog.Accepted:return
        o=d.options();self.root=o.root
        self.recorder=Recorder(self.client,o);self.notice.setText("Starting session…")
    def show_folder(self):
        if self.recorder:
            folder=self.recorder.snapshot().get("folder")
            if folder and Path(folder).is_dir():G.QDesktopServices.openUrl(C.QUrl.fromLocalFile(folder))
    def record_stop(self):
        if self.recorder:self.recorder.stop_recording()
    def painted(self,frame):
        # Count actual unique displayed frame IDs, not paint events or timer ticks.
        pkt=frame.decoded.packet;key=(pkt.frame_id,pkt.sensor_ns)
        if key!=self.last_painted:
            self.last_painted=key;self.presented.append(time.monotonic());self.render_times.append(frame.render_ms)
        if self.recorder:self.recorder.offer(frame)
    def tick(self):
        now=time.monotonic()
        if self.pair_job:
            _,result=self.pair_job.result.get()
            if result:
                self.pair_job=None;self.connect.setEnabled(True)
                if result.client:self.connected(result.client)
                else:self.notice.setText(result.error)
        live=False
        if self.receiver and self.renderer:
            _,h=self.receiver.health.get();_,s=self.receiver.status.get()
            if s:self.status=s[0]
            seq,frame=self.renderer.output.get()
            live=bool(frame and now-frame.decoded.packet.received_at<2.5 and h and h[0]=="live")
            if live and seq!=self.last_render_seq:
                self.last_render_seq=seq;self.frame=frame;self.video.set_frame(frame)
                if self.fs_video:self.fs_video.set_frame(frame)
            if not live and self.frame:
                self.frame=None;self.video.set_frame(None);self.faces.update_data(None,{});self.face_count.setText("0 detected")
                if self.fs_video:self.fs_video.set_frame(None)
            self.connection.setText("LAN LIVE" if live else ("PAIR AGAIN" if h and h[0]=="auth" else "CONNECTING"))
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
                old_t,old_cpu=self.cpu_clock;current_cpu=time.process_time()
                cpu=100*(current_cpu-old_cpu)/max(.001,now-old_t)/max(1,os.cpu_count() or 1)
                self.cpu_clock=(now,current_cpu)
                try:rss=self.process.memory_info().rss/1024**2 if self.process else None
                except OSError:rss=None
                self.local_metrics.setText("Desktop CPU "+fmt(cpu,"%")+" · RAM "+fmt(rss," MiB",0))
                recent=[t for t in self.presented if now-t<=2.0]
                fps=(len(recent)-1)/(recent[-1]-recent[0]) if len(recent)>1 and live else None
                ordered=sorted(self.render_times);p95=ordered[min(len(ordered)-1,int(.95*len(ordered)))] if ordered and live else None
                fresh=s and now-s[1]<3
                for k,v in (("capture",fmt(st.get("capture",{}).get("fps_sustained")," fps") if fresh else "—"),("ai",fmt(st.get("hailo",{}).get("fps_sustained")," fps") if fresh else "—"),("display",fmt(fps," fps")),("latency",fmt(p95," ms")),("temp",fmt(sysm.get("temperature_c")," °C") if fresh else "—"),("ram",fmt(sysm.get("ram_used_mib")," MiB",0) if fresh else "—")):
                    self.metrics[k].setText(v)
        busy=bool(self.recorder and self.recorder.thread.is_alive())
        self.rec.setEnabled(bool(live and not busy and not self.closing));self.connect.setEnabled(not busy and not self.pair_job and not self.closing)
        if self.recorder:
            state=self.recorder.snapshot();mode=state.get("state")
            self.open_folder.setVisible(bool(state.get("folder") and mode in ("complete","error")))
            self.stop_rec.setEnabled(mode in ("starting","recording","reconnecting") and not self.closing)
            self.session_label.setText(f"{mode.upper()} · {state.get('frames',0)} 4K / {state.get('display_frames',0)} drawn · {state.get('history_missing',0)} gaps")
            if mode in ("complete","error"):
                self.notice.setText((state.get("message") or mode)+("  ·  "+state["folder"] if state.get("folder") else ""))
            elif mode in ("exporting","sampling","rendering","stopping"):
                self.notice.setText(mode.capitalize()+" session…")
        if self.closing and not busy:self.close()
    def closeEvent(self,event):
        if self.recorder and self.recorder.thread.is_alive():
            if not self.closing:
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
    app=W.QApplication(sys.argv[:1]);app.setApplicationName("JR-CORE MicroVision")
    win=Window(args.url,args.root)
    if args.self_test:
        assert win.video and win.faces and win.rec and win.pin
        if getattr(sys,"frozen",False):
            import PIL, psutil
            assert find_ffmpeg() and Path(find_ffmpeg()).is_file()
        print("Qt native startup OK:",BINDING);win.close();return 0
    win.show();return run_app(app)
if __name__=="__main__":sys.exit(main())
