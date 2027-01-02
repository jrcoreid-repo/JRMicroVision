#!/usr/bin/env python3
"""Independent ILI9341 service. Reads private local status; never powers off."""
import argparse
import signal
import threading
import time
from pathlib import Path
from tft_preview import TFT,boot,dashboard,shutdown_screen,load_logo
from tft_status import STATUS_PATH,read

def link_state(path=Path("/sys/class/net/eth0")):
    try:
        link=(path/"carrier").read_text().strip()=="1"
    except OSError:link=False
    speed=None
    if link:
        try:
            v=int((path/"speed").read_text());speed=v if v>0 else None
        except (OSError,ValueError):pass
    return dict(link=link,link_speed=speed)

def live_state(path,now=None):
    now=time.monotonic() if now is None else now
    d=read(path,now)
    d.update(link_state())
    if d.get("recording") and type(d.get("record_since")) in (int,float):
        d["record_elapsed"]=max(0,now-d["record_since"])
    return d

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--status-file",default=STATUS_PATH)
    p.add_argument("--snapshot",type=Path,help="Write one real-state PNG without opening SPI")
    args=p.parse_args();logo=load_logo()
    if args.snapshot:
        dashboard(logo=logo,data=live_state(args.status_file)).save(args.snapshot);return
    stop=threading.Event()
    def signal_stop(*_):stop.set()
    signal.signal(signal.SIGTERM,signal_stop);signal.signal(signal.SIGINT,signal_stop)
    with TFT() as display:
        prev=boot(0,logo,False);display.update(prev,None);start=time.monotonic()
        while not stop.is_set() and time.monotonic()-start<5:
            p=min(1,(time.monotonic()-start)/5)
            im=boot(p,logo,False);display.update(im,prev);prev=im
            stop.wait(.2)
        pending=None
        while not stop.is_set():
            begin=time.monotonic()
            state=live_state(args.status_file,begin)
            if state.get("phase") in ("shutdown","shutdown_unknown"):
                pending=state["phase"]
                # Indeterminate progress: request may be delayed or fail; never claim halt completed.
                im=shutdown_screen((begin-state["at"])%4/4,logo,False,
                    "Poweroff requested" if pending=="shutdown" else "Poweroff status unknown")
            else:
                pending=None
                im=dashboard(logo=logo,data=state)
            display.update(im,prev);prev=im
            stop.wait(max(0,.5-(time.monotonic()-begin)))
        detail="Poweroff requested" if pending=="shutdown" else "Poweroff status unknown" if pending=="shutdown_unknown" else "Stopping service"
        # systemd stops the display after engine. This screen does not assert the OS has halted.
        display.update(shutdown_screen(.8,logo,False,detail),prev)
        time.sleep(.6)
    print("jrcore TFT display stopped",flush=True)

if __name__=="__main__":main()
