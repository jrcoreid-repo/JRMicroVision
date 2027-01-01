import json,tempfile,threading,unittest
from pathlib import Path
from record_session import record

class TailTests(unittest.TestCase):
    def test_bounded_drain(self):
        stop=threading.Event()
        class Client:
            calls=0
            def info(self):
                self.calls+=1
                return dict(run_id="test",latest=0 if self.calls==1 else 3,sources={},preview_frame=0,
                            resolution=[64,48],preview_resolution=[64,48],fps=15)
            def next(self,cursor,run_id):
                k=cursor+1
                if k==1:stop.set()
                return (dict(run_id="test",event_id=k,kind="video",source_seq=k,sensor_ns=k*100_000_000,
                             published_monotonic_ns=k*100_000_000),b"\xff\xd8test\xff\xd9")
        with tempfile.TemporaryDirectory() as d:
            path=record(Client(),Path(d),5,stop,lambda _:None,0,{"drain_on_stop":True})
            m=json.loads((path/"session.json").read_text())
            self.assertEqual(m["counts"]["video"],3)
            self.assertEqual(m["stop_tail"],"drained")
            self.assertEqual(m["stop_event_cutoff"],3)
