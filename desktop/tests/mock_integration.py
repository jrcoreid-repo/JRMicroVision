"""Manual end-to-end Linux/Windows dev smoke; generated frames, no physical camera.
Run from repository root with desktop dependencies installed and PYTHONPATH as README.
"""
import json,os,subprocess,sys,tempfile,time
from pathlib import Path
from qt_compat import QtWidgets,QtCore
from app import Window
from recording import Options,Recorder
from camera_settings import CameraDialog,get_state
from record_session import EdgeClient
from urllib.error import HTTPError

def wait(app,predicate,timeout=12):
    until=time.monotonic()+timeout
    while time.monotonic()<until:
        app.processEvents()
        if predicate():return
        time.sleep(.015)
    raise AssertionError("Timed out waiting for expected state")

def main():
    root=Path(__file__).resolve().parents[2]
    profile_dir=tempfile.TemporaryDirectory()
    profile=Path(profile_dir.name)/"camera.json"
    proc=subprocess.Popen([sys.executable,str(root/"edge/main.py"),"--mock","--host","127.0.0.1","--port","18947",
        "--width","1280","--height","720","--preview-width","1280","--preview-height","720","--recording-enabled","--record-buffer-mib","16","--camera-profile",str(profile),"--duration","45"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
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
            assert win.video.link_state=="live" and not win.video.link_timer.isActive()
            assert win.camera_controls
            wait(app,lambda:bool(win.status.get("system",{}).get("ethernet")))
            assert win.status["system"]["ethernet"]["reason"]=="mock"
            assert win.net_rate.text()=="—"
            dialog=CameraDialog(win,win.client,win.camera_snapshot);dialog.show()
            wait(app,lambda:dialog.job is None and bool(dialog.controls))
            assert dialog.state["mock"] and dialog.controls["auto_exposure"].isChecked()
            dialog.controls["auto_exposure"].setChecked(False)
            dialog.controls["exposure_us"].set_value(20000)
            dialog.controls["gain"].set_value(2)
            dialog.controls["brightness"].set_value(.3)
            before=win.frame.decoded.packet.frame_id
            dialog.submit()
            wait(app,lambda:dialog.job is None)
            assert dialog.state["revision"]==1 and dialog.state["settings"]["brightness"]==.3
            assert dialog.state["settings"]["exposure_us"]==20000
            wait(app,lambda:win.frame is not None and win.frame.decoded.packet.frame_id>before+4)
            state=get_state(win.client)
            bad=dict(state["settings"],exposure_us=9999999)
            try:win.client.post("/camera/settings",{"settings":bad});raise AssertionError("invalid shutter accepted")
            except HTTPError as e:assert e.code==400
            try:EdgeClient(win.client.url,"").get("/camera/settings");raise AssertionError("unauthenticated control access")
            except HTTPError as e:assert e.code==401
            assert dialog.save.isEnabled()
            dialog.submit("save");wait(app,lambda:dialog.job is None)
            assert dialog.state["revision"]==2 and dialog.state["profile_matches"]
            assert json.loads(profile.read_text())["settings"]["brightness"]==.3
            dialog.reset_values();dialog.submit();wait(app,lambda:dialog.job is None)
            assert dialog.state["revision"]==3 and dialog.state["settings"]["auto_exposure"]
            assert not dialog.state["profile_matches"] and profile.exists()
            dialog.submit("restore");wait(app,lambda:dialog.job is None)
            assert dialog.state["revision"]==4 and not dialog.state["profile_saved"] and not profile.exists()
            dialog.close();app.processEvents()
            win.layers["heat"].setChecked(True)
            wait(app,lambda:win.frame is not None and win.frame.heat_applied)
            win.recorder=Recorder(win.client,Options(Path(d),5,False))
            wait(app,lambda:win.recorder.snapshot().get("frames",0)>=15)
            activity=win.traffic.snapshot();assert activity["tx"][0]>0 and activity["rx"][0]>0
            state=get_state(win.client);assert state["locked"]
            try:win.client.post("/camera/settings",{"settings":state["settings"]});raise AssertionError("recording camera change accepted")
            except HTTPError as e:assert e.code==409
            start=win.recorder.snapshot();print("Recording:",start,flush=True)
            win.record_stop()
            assert not win.rec.isEnabled() and not win.stop_rec.isEnabled()
            assert win.session_feedback.isVisible()
            wait(app,lambda:not win.recorder.thread.is_alive(),20)
            wait(app,lambda:win.feedback_title.text()=="Session saved" and win.rec.isEnabled())
            assert win.open_folder.isVisible() and not win.feedback_progress.isVisible()
            state=win.recorder.snapshot();assert state["state"]=="complete" and state["raw_saved"] and state["csv_saved"],state
            win.dismiss_session_feedback();app.processEvents()
            assert not win.session_feedback.isVisible()
            path=Path(state["folder"]);m=json.loads((path/"session.json").read_text())
            assert m["counts"]["video"]>0 and m["counts"].get("preview",0)==0 and m["history_missing"]==0
            assert m["source"]["archive_preview"] is False and m["preview_discarded"]==0
            assert not list(path.rglob("*720p*")) and not (path/"display").exists()
            assert not (path/"data/preview_frames.csv").exists()
            assert (path/"data/telemetry.csv").exists()
            assert "ethernet_total_bps" in (path/"data/telemetry.csv").read_text().splitlines()[0]
            assert len((path/"data/camera_controls.csv").read_text().splitlines())>1
            assert m["source"]["camera"]["revision"]==4
            print("MOCK PASS",m["counts"],activity,flush=True)
            win.disconnect()
            assert win.video.link_state=="waiting" and not win.video.link_timer.isActive()
            win.close();app.processEvents()
    finally:
        if win:
            if win.recorder and win.recorder.thread.is_alive():win.record_stop();win.recorder.thread.join(15)
            if win.receiver:win.receiver.close()
            if win.renderer:win.renderer.close()
        proc.terminate()
        try:proc.wait(10)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
        profile_dir.cleanup()
if __name__=="__main__":main()
