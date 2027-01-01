"""Pairing and exclusive recorder leases for the private Ethernet link."""
from collections import deque
import hmac
import secrets
import threading
import time

class Pairing:
    def __init__(self,pin,token,clock=time.monotonic):
        self.pin=pin;self.token=token;self.clock=clock
        self.failures=deque();self.lock=threading.Lock()

    def attempt(self,pin):
        with self.lock:
            now=self.clock()
            while self.failures and now-self.failures[0]>=60:self.failures.popleft()
            if len(self.failures)>=5:return 429,None
            if isinstance(pin,str) and len(pin)==6 and pin.isascii() and pin.isdigit() and hmac.compare_digest(pin,self.pin):
                return 200,self.token
            self.failures.append(now)
            return 401,None

class Lease:
    """Server-local lease, managed under the cache condition lock."""
    def __init__(self,gate,clock=time.monotonic,ttl=20):
        self.gate=gate;self.clock=clock;self.ttl=ttl;self.id=None;self.expires=0.
    def active(self):
        if self.id is not None and self.clock()>=self.expires:self.finish()
        return self.id is not None
    def begin(self):
        if self.active():return None
        self.id=secrets.token_urlsafe(18);self.expires=self.clock()+self.ttl
        self.gate.set();return self.id
    def renew(self,id_):
        if not self.active() or not isinstance(id_,str) or not hmac.compare_digest(id_,self.id):return False
        self.expires=self.clock()+self.ttl;return True
    def finish(self):
        self.id=None;self.expires=0.;self.gate.clear()
