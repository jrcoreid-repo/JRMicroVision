"""Direct private-LAN client. No browser, local web server or inference runtime."""
import json
import threading
import time
from dataclasses import dataclass
from urllib.error import HTTPError
from qt_compat import QtGui
from protocol import Latest, MAX_PREVIEW, parse_packet
from record_session import EdgeClient

@dataclass(frozen=True)
class Decoded:
    packet: object
    image: object

@dataclass(frozen=True)
class ConnectionResult:
    client: object | None
    error: str = ""

class PairAttempt:
    def __init__(self,url,pin):
        self.result=Latest()
        self.thread=threading.Thread(target=self.run,args=(url,pin),daemon=True,name="pairing")
        self.thread.start()
    def run(self,url,pin):
        try:
            client=EdgeClient(url,"")
            client.pair(pin)
            info=client.info()
            if not info.get("version","").startswith("edge-v0.6."):
                raise ValueError("Expected edge-v0.6.x recording protocol")
            if info.get("preview_resolution")!=[1280,720]:
                # Mock/dev accepts other 16:9 dimensions; UI reports actual geometry.
                w,h=info.get("preview_resolution",(0,0))
                if not (0<w<=1920 and 0<h<=1080 and w*9==h*16):
                    raise ValueError("Unsupported preview geometry")
            self.result.put(ConnectionResult(client))
        except HTTPError as exc:
            self.result.put(ConnectionResult(None,{401:"PIN incorrect",429:"Too many attempts; wait 60 seconds",503:"Start the Pi with --recording-enabled"}.get(exc.code,f"Pairing failed (HTTP {exc.code})")))
        except Exception as exc:
            self.result.put(ConnectionResult(None,str(exc)[:180]))

class Receiver:
    def __init__(self,client):
        # Keep recorder lease/cursor in its own client.
        self.client=EdgeClient(client.url,client.token)
        self.latest=Latest();self.status=Latest();self.motion=Latest();self.health=Latest()
        self.stop=threading.Event();self.heat=threading.Event()
        self.threads=[threading.Thread(target=self.video,daemon=True,name="video-rx"),
                      threading.Thread(target=self.aux,daemon=True,name="metadata-rx")]
        for t in self.threads:t.start()
    def close(self):self.stop.set()
    def video(self):
        after=0;last_at=time.monotonic()
        while not self.stop.is_set():
            try:
                data=self.client.get(f"/frame?after={after}",MAX_PREVIEW)
                if data is None:
                    if time.monotonic()-last_at>3:
                        after=0;self.health.put(("stale","Waiting for live frames"));self.latest.clear()
                    continue
                pkt=parse_packet(data)
                if pkt.frame_id<=after:
                    raise ValueError("Non-increasing preview frame ID")
                # Check JPEG dimensions before decoding. QImageReader supports header size.
                from qt_compat import QtCore
                buffer=QtCore.QBuffer()
                buffer.setData(pkt.jpeg);buffer.open(QtCore.QIODevice.ReadOnly)
                reader=QtGui.QImageReader(buffer,b"JPEG")
                size=reader.size()
                if size.width()<=0 or size.height()<=0 or size.width()>1920 or size.height()>1080:
                    raise ValueError("Unsupported JPEG dimensions")
                image=reader.read()
                if image.isNull():raise ValueError("JPEG decode failed")
                if self.stop.is_set():break
                last_at=time.monotonic();after=pkt.frame_id
                self.latest.put(Decoded(pkt,image));self.health.put(("live","Connected"))
            except HTTPError as exc:
                self.latest.clear();self.health.put(("auth" if exc.code==401 else "stale","Pair again" if exc.code==401 else f"HTTP {exc.code}"))
                if exc.code==401:break
                after=0;self.stop.wait(.6)
            except Exception as exc:
                self.latest.clear();self.health.put(("stale",str(exc)[:100]));after=0
                self.stop.wait(.4)
    def aux(self):
        status_due=0.;motion_due=0.
        while not self.stop.is_set():
            now=time.monotonic()
            try:
                if now>=status_due:
                    data=self.client.get("/status",2*1024*1024)
                    value=json.loads(data)
                    if isinstance(value,dict):self.status.put((value,time.monotonic()))
                    status_due=now+1
                if self.heat.is_set() and now>=motion_due:
                    data=self.client.get("/motion",512*1024)
                    value=json.loads(data)
                    self.motion.put((value,time.monotonic()));motion_due=now+.2
                elif not self.heat.is_set() and self.motion.get()[1] is not None:self.motion.clear()
            except HTTPError as exc:
                if exc.code==401:break
                self.stop.wait(.5)
            except Exception:
                self.stop.wait(.5)
            self.stop.wait(.025)
