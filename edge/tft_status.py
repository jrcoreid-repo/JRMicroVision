"""Private, best-effort telemetry mailbox on tmpfs. Never publishes PIN to HTTP."""
import json
import os
import tempfile
import time
from pathlib import Path

STATUS_PATH="/run/jrcore-tft/status.json"
MAX_BYTES=8192

def publish(path,phase,data=None):
    if not path:return False
    target=Path(path);tmp=None
    try:
        payload=json.dumps(dict(data or {},phase=phase,at=time.monotonic()),allow_nan=False,separators=(",",":")).encode()
        if len(payload)>MAX_BYTES:return False
        with tempfile.NamedTemporaryFile(dir=target.parent,prefix=".status-",delete=False) as f:
            tmp=f.name;f.write(payload)
        os.replace(tmp,target);tmp=None
        return True
    except (OSError,TypeError,ValueError):
        return False  # Display is optional; never stall/stop capture for it.
    finally:
        if tmp:
            try:os.unlink(tmp)
            except OSError:pass

def read(path,now=None):
    now=time.monotonic() if now is None else now
    try:
        with open(path,"rb") as f:raw=f.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:return {}
        d=json.loads(raw)
        if not isinstance(d,dict) or d.get("phase") not in ("initializing","live","shutdown","shutdown_unknown"):return {}
        age=now-d["at"]
        limit=45 if d["phase"] in ("shutdown","shutdown_unknown") else 5
        if type(d["at"]) not in (int,float) or not 0<=age<=limit:return {}
        return d
    except (OSError,ValueError,TypeError,KeyError):return {}
