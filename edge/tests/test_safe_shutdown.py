"""HTTP route integration with a fake peer address and patched command.
Never calls sudo, systemctl, hardware or shutdown."""
import json
import socket
import subprocess
import threading
import time
import unittest
from unittest.mock import patch
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from session_control import Lease,Poweroff,POWEROFF_COMMAND
from server import BoundedHTTP,serve
from main import arguments
from shared import Stats
import multiprocessing as mp

class PoweroffTests(unittest.TestCase):
    def test_reservation_and_active_recorder(self):
        lease=Lease(threading.Event())
        self.assertEqual(Poweroff(False).reserve(lease),503)
        p=Poweroff(True);lease.begin()
        self.assertEqual(p.reserve(lease),409)
        lease.finish();self.assertEqual(p.reserve(lease),200)
        self.assertEqual(p.reserve(lease),409)
    def test_fixed_command_only(self):
        p=Poweroff(True)
        with patch("session_control.subprocess.run") as run:
            self.assertEqual(p.queue(),"queued")
            self.assertEqual(run.call_args.args[0],POWEROFF_COMMAND)
            self.assertNotIn("shell",run.call_args.kwargs)
            run.side_effect=subprocess.TimeoutExpired(POWEROFF_COMMAND,3)
            self.assertEqual(p.queue(),"unknown")
            run.side_effect=subprocess.CalledProcessError(1,POWEROFF_COMMAND)
            self.assertEqual(p.queue(),"failed")

    def test_http_token_confirmation_lease_and_shutdown(self):
        # Local test server receives real HTTP. Only the peer address and
        # privileged queue invocation are simulated.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1",0));port=probe.getsockname()[1]
        with patch("sys.argv",["main.py","--recording-enabled","--host","127.0.0.1","--port",str(port)]):
            cfg=arguments()
        cfg.safe_shutdown=True
        stop=threading.Event();gate=threading.Event()
        ctx=mp.get_context("spawn");stats={"capture":Stats(ctx),"network":Stats(ctx)}
        class Empty:
            def get(self,_):return None
        empty=Empty();peer=["127.0.0.1"]
        class TestHTTP(BoundedHTTP):
            def process_request(self,request,address):
                super().process_request(request,(peer[0],address[1]))
        def request(path,obj=None,auth=True):
            headers={"Authorization":"Bearer "+cfg.record_token} if auth else {}
            data=None if obj is None else json.dumps(obj).encode()
            if data is not None:headers["Content-Type"]="application/json"
            try:
                with urlopen(Request(f"http://127.0.0.1:{port}"+path,data=data,headers=headers),timeout=3) as r:
                    return r.status,json.loads(r.read())
            except HTTPError as e:return e.code,None
        def poweroff(auth=True,obj=None):
            return request("/control/shutdown",{"confirm":"poweroff"} if obj is None else obj,auth)[0]
        with patch("server.BoundedHTTP",TestHTTP),patch("session_control.subprocess.run") as command:
            t=threading.Thread(target=serve,args=(cfg,stop,empty,empty,empty,empty,stats,stats["network"],None,gate))
            t.start()
            try:
                for _ in range(100):
                    try:
                        code,info=request("/record/info")
                        break
                    except OSError:time.sleep(.02)
                else:self.fail("test server did not start")
                self.assertTrue(info["safe_shutdown"])
                self.assertEqual(poweroff(False),401)
                self.assertEqual(poweroff(),403)
                peer[0]="10.77.0.1"
                self.assertEqual(poweroff(obj={}),400)
                code,info=request("/record/start",{})
                self.assertEqual(code,200)
                self.assertEqual(poweroff(),409)
                command.assert_not_called()
                self.assertEqual(request("/record/stop",{"lease":info["lease"]})[0],200)
                command.side_effect=subprocess.CalledProcessError(1,POWEROFF_COMMAND)
                self.assertEqual(poweroff(),503)
                # Failed helper does not strand the recorder.
                code,info=request("/record/start",{})
                self.assertEqual(code,200)
                self.assertEqual(request("/record/stop",{"lease":info["lease"]})[0],200)
                command.side_effect=None
                self.assertEqual(poweroff(),200)
                self.assertTrue(stop.wait(2))
                self.assertEqual(command.call_count,2)
            finally:
                stop.set();t.join(4)
                self.assertFalse(t.is_alive())
