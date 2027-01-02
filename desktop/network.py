"""Direct private-LAN client. No browser, local web server or inference runtime."""
import json
import math
import threading
import time
from dataclasses import dataclass
from urllib.error import HTTPError
from qt_compat import QtGui
from protocol import Latest, MAX_PREVIEW, parse_packet
from record_session import EdgeClient

class TrafficActivity:
    """Shared per-connection HTTP send/receive event counters, not OS NIC packets."""
    def __init__(self):
        self.lock=threading.Lock();self.events={"tx":(0,0.),"rx":(0,0.)}
    def mark(self,direction):
        with self.lock:
            count,_=self.events[direction]
            self.events[direction]=(count+1,time.monotonic())
    def snapshot(self):
        with self.lock:return dict(self.events)

class TrafficPulse:
    """Rate-limit visible flashes; every flash consumes actual fresh activity."""
    def __init__(self):self.count=0;self.until=0.;self.ready=0.
    def update(self,event,now):
        count,at=event
        if count<self.count:self.__init__()
        if count!=self.count and now>=self.ready and 0<=now-at<=.25:
            self.count=count;self.until=now+.10;self.ready=now+.20
        return now<self.until


def format_bps(bps):
    """SI bit/s (not bytes/s); retain resolution for low-rate LAN traffic."""
    if type(bps) not in (int,float) or not math.isfinite(bps) or bps<0:return "—"
    return f"{bps/1e6:.1f} Mbps" if bps>=1e6 else f"{bps/1e3:.1f} Kbps"

def ethernet_display(status):
    """Display only real eth0 rates from the device; never substitute archive bitrate."""
    if not isinstance(status,dict):return "—","No fresh Ethernet telemetry."
    system=status.get("system")
    net=system.get("ethernet") if isinstance(system,dict) else None
    if not isinstance(net,dict) or net.get("interface")!="eth0" or net.get("source")!="linux_netdev_bytes":
        return "—","Ethernet telemetry requires jrcore-edgeAI v0.6.5 or later."
    if net.get("available") is not True:
        reason={"warming_up":"Measuring Ethernet traffic…","mock":"Ethernet measurement disabled in mock mode.",
                "link_down":"Ethernet link is down.","counter_reset_or_gap":"Waiting for a new Ethernet sample."}.get(net.get("reason"),"Ethernet counters unavailable.")
        return "—",reason
    tx=net.get("tx_bps");rx=net.get("rx_bps")
    if any(type(n) not in (int,float) or not math.isfinite(n) or n<0 for n in (tx,rx)):
        return "—","Invalid Ethernet sample."
    total=format_bps(tx+rx)
    return total,(f"jrcore-edgeAI eth0 · total {total}\n"
                  f"Device TX → LAN: {format_bps(tx)}\nDevice RX ← LAN: {format_bps(rx)}\n"
                  "TX + RX of the Ethernet interface, including other LAN traffic. Wi-Fi excluded. Approx. 1-second sample.")

@dataclass(frozen=True)
class Decoded:
    packet: object
    image: object

@dataclass(frozen=True)
class ConnectionResult:
    client: object | None
    error: str = ""
    safe_shutdown: bool = False
    camera_controls: bool = False

class PairAttempt:
    def __init__(self,url,pin,activity=None):
        self.result=Latest()
        self.thread=threading.Thread(target=self.run,args=(url,pin,activity),daemon=True,name="pairing")
        self.thread.start()
    def run(self,url,pin,activity):
        try:
            client=EdgeClient(url,"",activity)
            client.pair(pin)
            info=client.info()
            if not info.get("version","").startswith("edge-v0.6."):
                raise ValueError("Expected jrcore-edgeAI v0.6.x recording protocol")
            if info.get("preview_resolution")!=[1280,720]:
                # Mock/dev accepts other 16:9 dimensions; UI reports actual geometry.
                w,h=info.get("preview_resolution",(0,0))
                if not (0<w<=1920 and 0<h<=1080 and w*9==h*16):
                    raise ValueError("Unsupported preview geometry")
            self.result.put(ConnectionResult(client,safe_shutdown=info.get("safe_shutdown") is True,camera_controls=info.get("camera_controls") is True))
        except HTTPError as exc:
            self.result.put(ConnectionResult(None,{401:"PIN incorrect",429:"Too many attempts; wait 60 seconds",503:"Start jrcore-edgeAI with --recording-enabled"}.get(exc.code,f"Pairing failed (HTTP {exc.code})")))
        except Exception as exc:
            self.result.put(ConnectionResult(None,str(exc)[:180]))

@dataclass(frozen=True)
class ShutdownResult:
    accepted: bool
    message: str
    uncertain: bool = False

class ShutdownAttempt:
    """One explicit authenticated request; never retry an ambiguous poweroff."""
    def __init__(self,client):
        self.result=Latest()
        self.thread=threading.Thread(target=self.run,args=(client,),daemon=True,name="poweroff-request")
        self.thread.start()
    def run(self,client):
        try:
            reply=EdgeClient(client.url,client.token,getattr(client,"activity",None)).post("/control/shutdown",{"confirm":"poweroff"})
            if reply.get("state")!="queued":
                self.result.put(ShutdownResult(False,"Poweroff response unknown. Check jrcore-edgeAI before restarting.",True))
                return
            self.result.put(ShutdownResult(True,"Poweroff queued. Wait for jrcore-edgeAI to finish shutdown before unplugging."))
        except HTTPError as exc:
            messages={401:"Pair again before requesting poweroff.",403:"jrcore-edgeAI Shutdown requires direct Ethernet (10.77.0.1).",
                      404:"Update jrcore-edgeAI to enable device shutdown.",409:"Poweroff refused: active recorder or shutdown already pending.",
                      503:"Poweroff helper unavailable. Check the jrcore-edgeAI installation."}
            self.result.put(ShutdownResult(False,messages.get(exc.code,"Poweroff status unknown. Check jrcore-edgeAI before restarting."),exc.code not in messages))
        except Exception:
            self.result.put(ShutdownResult(False,"Poweroff status unknown. Check jrcore-edgeAI before restarting.",True))

class Receiver:
    def __init__(self,client):
        # Keep recorder lease/cursor in its own client.
        self.client=EdgeClient(client.url,client.token,getattr(client,"activity",None))
        self.latest=Latest();self.status=Latest();self.motion=Latest();self.audio=Latest();self.health=Latest()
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
        status_due=0.;motion_due=0.;audio_due=0.;audio_enabled=False
        while not self.stop.is_set():
            now=time.monotonic()
            try:
                if now>=status_due:
                    data=self.client.get("/status",2*1024*1024)
                    value=json.loads(data)
                    if isinstance(value,dict):
                        self.status.put((value,time.monotonic()));audio_enabled=value.get("audio_enabled") is True
                    status_due=now+1
                if audio_enabled and now>=audio_due:
                    data=self.client.get("/audio",32*1024)
                    value=json.loads(data)
                    if isinstance(value,dict) and value.get("state")=="live":self.audio.put((value,time.monotonic()))
                    else:self.audio.clear()
                    audio_due=now+.1
                elif not audio_enabled and self.audio.get()[1] is not None:self.audio.clear()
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
