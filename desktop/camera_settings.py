"""Native camera setup dialog. Network calls run off the Qt GUI thread."""
import json
import threading
import time
from urllib.error import HTTPError
from qt_compat import QtCore as C,QtWidgets as W,Qt
from protocol import Latest
from record_session import EdgeClient

ORDER=(
    ("auto_exposure","Auto exposure"),
    ("exposure_us","Shutter / exposure"),
    ("gain","Analogue gain"),
    ("ev","Exposure compensation"),
    ("flicker_hz","Anti-flicker"),
    ("auto_white_balance","Auto white balance"),
    ("red_gain","White balance · red"),
    ("blue_gain","White balance · blue"),
    ("brightness","Brightness"),
    ("contrast","Contrast"),
    ("saturation","Saturation"),
    ("sharpness","Sharpness"),
)

def get_state(client):
    data=client.get("/camera/settings",64*1024)
    obj=json.loads(data)
    if not isinstance(obj,dict) or not isinstance(obj.get("capabilities"),dict):raise ValueError("Invalid camera state")
    return obj

class CameraJob:
    def __init__(self,client,settings=None):
        self.result=Latest()
        self.thread=threading.Thread(target=self.run,args=(client,settings),daemon=True,name="camera-control")
        self.thread.start()
    def run(self,client,settings):
        try:
            c=EdgeClient(client.url,client.token,getattr(client,"activity",None))
            if settings is None:self.result.put((get_state(c),"",False));return
            reply=c.post("/camera/settings",{"settings":settings})
            ident=reply["request_id"];deadline=time.monotonic()+4
            while time.monotonic()<deadline:
                state=get_state(c)
                if state.get("ack_id")==ident:
                    self.result.put((state,state.get("error") or "",True));return
                time.sleep(.12)
            self.result.put((None,"Adjustment acknowledgement timed out. Reload to check settings; do not retry blindly.",True))
        except HTTPError as exc:
            message={400:"Invalid camera setting; reload supported ranges.",401:"Pair again to adjust the camera.",404:"Update jrcore-edgeAI to v0.6.3.",409:"Camera controls are locked or another adjustment is pending.",503:"Camera not ready or controls unavailable."}.get(exc.code,f"Camera request failed (HTTP {exc.code}). Reload before retrying.")
            self.result.put((None,message,settings is not None))
        except Exception:
            self.result.put((None,"Camera request failed or status unknown. Reload to check current settings.",settings is not None))

class ScaleControl(W.QWidget):
    def __init__(self,key,spec):
        super().__init__();self.spec=spec;self.scale=1000 if key=="exposure_us" else 1
        self.lo=spec["min"]/self.scale;self.hi=spec["max"]/self.scale
        row=W.QHBoxLayout(self);row.setContentsMargins(0,0,0,0);row.setSpacing(8)
        self.slider=W.QSlider(Qt.Horizontal);self.slider.setRange(0,1000)
        self.spin=W.QDoubleSpinBox();self.spin.setDecimals(3);self.spin.setRange(self.lo,self.hi)
        self.spin.setSingleStep(.1 if self.scale==1000 else .05)
        self.spin.setSuffix(" ms" if key=="exposure_us" else (" ×" if spec.get("unit")=="x" else " EV" if spec.get("unit")=="EV" else ""))
        self.spin.setMinimumWidth(105)
        row.addWidget(self.slider,1);row.addWidget(self.spin)
        self.slider.valueChanged.connect(self.from_slider);self.spin.valueChanged.connect(self.from_spin)
        self.set_value(spec["default"])
    def from_slider(self,n):
        self.spin.setValue(self.lo+(self.hi-self.lo)*n/1000)
    def from_spin(self,v):
        blocker=C.QSignalBlocker(self.slider)
        self.slider.setValue(round(1000*(v-self.lo)/max(1e-9,self.hi-self.lo)))
        del blocker
    def set_value(self,v):
        self.spin.setValue(v/self.scale);self.from_spin(self.spin.value())
    def value(self):
        v=max(self.spec["min"],min(self.spec["max"],self.spin.value()*self.scale))
        return int(round(v)) if self.spec["kind"]=="int" else v

class CameraDialog(W.QDialog):
    def __init__(self,parent,client,status_provider):
        super().__init__(parent);self.client=client;self.provider=status_provider;self.job=None
        self.setWindowTitle("Camera settings · jrcore-edgeAI");self.resize(510,580)
        if parent is not None:self.move(parent.geometry().right()-530,parent.geometry().top()+65)
        self.caps={};self.controls={};self.actual={};self.state={};self.needs_reload=True
        layout=W.QVBoxLayout(self);layout.setContentsMargins(16,14,16,14);layout.setSpacing(8)
        self.readout=W.QLabel("Loading camera controls…");self.readout.setWordWrap(True);self.readout.setObjectName("metric");layout.addWidget(self.readout)
        scroll=W.QScrollArea();scroll.setWidgetResizable(True)
        self.form_widget=W.QWidget();self.form=W.QFormLayout(self.form_widget);self.form.setContentsMargins(2,0,6,0);self.form.setSpacing(6)
        scroll.setWidget(self.form_widget);layout.addWidget(scroll,1)
        note=W.QLabel("Apply changes to the camera while viewing live video. Controls are locked during recording. Focus and aperture on the HQ lens are manual.");note.setWordWrap(True);note.setObjectName("muted");layout.addWidget(note)
        self.message=W.QLabel("Reading supported ranges…");self.message.setWordWrap(True);layout.addWidget(self.message)
        row=W.QHBoxLayout();self.reload=W.QPushButton("Reload");self.reset=W.QPushButton("Auto / defaults")
        self.apply=W.QPushButton("Apply");self.apply.setObjectName("primary");self.close_button=W.QPushButton("Close")
        row.addWidget(self.reload);row.addWidget(self.reset);row.addStretch();row.addWidget(self.apply);row.addWidget(self.close_button)
        layout.addLayout(row)
        self.reload.clicked.connect(self.load);self.reset.clicked.connect(self.reset_values);self.apply.clicked.connect(self.submit);self.close_button.clicked.connect(self.reject)
        self.timer=C.QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(100)
        self.load()
    def load(self):
        if self.job:return
        self.job=CameraJob(self.client);self.message.setText("Reading supported ranges…");self.enable()
    def enable(self):
        idle=self.job is None
        ready=idle and bool(self.controls) and not self.needs_reload and not self.state.get("locked")
        for b in (self.apply,self.reset):b.setEnabled(ready)
        self.reload.setEnabled(idle);self.close_button.setEnabled(idle)
        self.form_widget.setEnabled(ready)
        self.sync_modes()
    def build(self,state):
        # Supported fields are whitelisted; no UI for unrecognized native controls.
        while self.form.rowCount():self.form.removeRow(0)
        self.caps=state["capabilities"];self.controls={};self.state=state
        for key,label in ORDER:
            if key not in self.caps:continue
            spec=self.caps[key]
            if spec["kind"]=="bool":
                field=W.QCheckBox("Enabled")
            elif spec["kind"]=="choice":
                field=W.QComboBox()
                for n in spec["values"]:field.addItem("Off" if n==0 else f"{n} Hz",n)
            else:field=ScaleControl(key,spec)
            self.form.addRow(label,field);self.controls[key]=field
        self.set_values(state["settings"])
        for key in ("auto_exposure","auto_white_balance"):
            if key in self.controls:self.controls[key].toggled.connect(lambda on,k=key:self.mode_changed(k,on))
        self.sync_modes()
    def set_values(self,values):
        for k,field in self.controls.items():
            v=values[k]
            blocker=C.QSignalBlocker(field)
            if isinstance(field,W.QCheckBox):field.setChecked(v)
            elif isinstance(field,W.QComboBox):field.setCurrentIndex(field.findData(v))
            else:field.set_value(v)
            del blocker
        self.sync_modes()
    def values(self):
        return {k:(f.isChecked() if isinstance(f,W.QCheckBox) else f.currentData() if isinstance(f,W.QComboBox) else f.value()) for k,f in self.controls.items()}
    def sync_modes(self):
        for key,auto,manual in (("auto_exposure","ev",("exposure_us","gain")),("auto_white_balance",None,("red_gain","blue_gain"))):
            is_auto=key in self.controls and self.controls[key].isChecked()
            for k in manual:
                if k in self.controls:self.controls[k].setEnabled(not is_auto)
            if auto in self.controls:self.controls[auto].setEnabled(key not in self.controls or is_auto)
            if key=="auto_exposure" and "flicker_hz" in self.controls:self.controls["flicker_hz"].setEnabled(key not in self.controls or is_auto)
    def mode_changed(self,key,on):
        if not on:
            if key=="auto_exposure":
                values={"exposure_us":self.actual.get("ExposureTime"),"gain":self.actual.get("AnalogueGain")}
            else:
                gains=self.actual.get("ColourGains") or (None,None);values={"red_gain":gains[0],"blue_gain":gains[1]}
            for k,v in values.items():
                if k in self.controls and type(v) in (int,float):self.controls[k].set_value(v)
        self.sync_modes()
    def reset_values(self):
        self.set_values({k:s["default"] for k,s in self.caps.items()})
        self.message.setText("Default values staged. Click Apply to send them.")
    def submit(self):
        if self.job or self.needs_reload or not self.controls:return
        self.job=CameraJob(self.client,self.values());self.message.setText("Sending camera settings…");self.enable()
    def tick(self):
        current=self.provider() or self.state
        if current.get("revision",0)<self.state.get("revision",0):current=self.state
        self.actual=current.get("actual") or {}
        def shown(key,fmt):
            v=self.actual.get(key);return format(v,fmt) if type(v) in (float,int) else "—"
        exposure=self.actual.get("ExposureTime")
        text=("Exposure "+(f"{exposure/1000:.2f} ms" if type(exposure) in (float,int) else "—")+
              f"  ·  Gain {shown('AnalogueGain','.2f')}×  ·  WB {shown('ColourTemperature','.0f')} K")
        if current.get("mock"):text="MOCK · "+text
        if self.readout.text()!=text:self.readout.setText(text)
        if not self.job:return
        _,result=self.job.result.get()
        if result is None:return
        self.job=None;state,error,applied=result
        if state is not None:
            self.needs_reload=False;self.build(state)
            self.message.setText(("Camera rejected settings: "+error) if error else
                "Settings submitted to camera. Wait for exposure and colour to settle." if applied else
                "Controls locked during active recording." if state.get("locked") else
                "Adjust values, then Apply." if self.controls else "No supported camera controls.")
        else:
            self.needs_reload=True;self.message.setText(error)
        self.enable()
    def reject(self):
        if self.job:return
        self.timer.stop();super().reject()
    def closeEvent(self,event):
        if self.job:event.ignore();return
        self.timer.stop();super().closeEvent(event)
