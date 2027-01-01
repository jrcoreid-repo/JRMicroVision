"""Manual end-to-end Linux/Windows dev smoke; generated frames, no physical camera.
Run from repository root with desktop dependencies installed and PYTHONPATH as README.
"""
import json,os,subprocess,sys,tempfile,time
from pathlib import Path
from qt_compat import QtWidgets,QtCore
from app import Window
from recording import Options,Recorder

def wait(app,predicate,timeout=12):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        app.processEvents()
        if predicate():return
        time.sleep(.015)
    raise AssertionError("Timed out waiting for expected state")

def main():
    root=Path(__file__).resolve().parents[2]
    proc=subprocess.Popen([sys.executable,str(root/"edge/main.py"),"--mock","--host","127.0.0.1","--port","18947",
        "--width","1280","--height","720","--preview-width","1280","--preview-height","720","--recording-enabled","--record-buffer-mib","16","--duration","45"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    app=QtWidgets.QApplication([])
    win=None
    try:
        pin=None
        for line in proc.stdout:
            if "pairing PIN:" in line:pin=line.strip().split(": ",1)[1];break
        assert pin,"Pi mock failed"
        with tempfile.TemporaryDirectory() as d:
            win=Window("http://127.0.0.1:18947",Path(d));win.resize(1100,780);win.show()
            time.sleep(.6)
            win.pin.setText(pin);win.toggle_connect()
            wait(app,lambda:win.frame is not None and len(win.presented)>3)
            print("Paired and displayed",len(win.presented),"frames",flush=True)
            win.layers["heat"].setChecked(True)
            wait(app,lambda:win.frame is not None and win.frame.heat_applied)
            win.recorder=Recorder(win.client,Options(Path(d),5,True))
            wait(app,lambda:win.recorder.snapshot().get("display_frames",0)>=15 and win.recorder.snapshot().get("frames",0)>=10)
            start=win.recorder.snapshot();print("Recording:",start,flush=True)
            win.record_stop()
            wait(app,lambda:not win.recorder.thread.is_alive(),20)
            state=win.recorder.snapshot();assert state["state"]=="complete",state
            path=Path(state["folder"]);m=json.loads((path/"session.json").read_text())
            assert m["counts"]["video"]>0 and m["counts"]["preview"]>0 and m["history_missing"]==0
            assert m["display_archive"]["frames"]>=15 and m["display_archive"]["kind"]=="native_qt_composite_jpeg"
            assert list(path.glob("display/*/display_preview.mkv"))
            assert (path/"data/telemetry.csv").exists()
            print("MOCK PASS",m["counts"],m["display_archive"],flush=True)
            win.close();app.processEvents()
    finally:
        if win:
            if win.recorder and win.recorder.thread.is_alive():win.record_stop();win.recorder.thread.join(15)
            if win.receiver:win.receiver.close()
            if win.renderer:win.renderer.close()
        proc.terminate()
        try:proc.wait(10)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
if __name__=="__main__":main()
