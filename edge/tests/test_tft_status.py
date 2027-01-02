import os
import tempfile
import time
import unittest
from pathlib import Path
from tft_status import publish,read

class TFTStatusTests(unittest.TestCase):
    def test_private_atomic_mailbox(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"status.json"
            self.assertTrue(publish(p,"live",dict(pin="012345",capture=15)))
            result=read(p)
            self.assertEqual(result["pin"],"012345")
            self.assertEqual(result["capture"],15)
            self.assertEqual(p.stat().st_mode & 0o777,0o600)
            self.assertEqual(read(p,result["at"]+6),{})
            self.assertTrue(publish(p,"shutdown"))
            self.assertNotIn("pin",read(p))
            self.assertEqual(read(p)["phase"],"shutdown")
            self.assertEqual(read(p,read(p)["at"]+46),{})
    def test_failure_does_not_raise(self):
        self.assertFalse(publish("/not-a-real-dir/status.json","live"))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"status.json"
            p.write_text("junk")
            self.assertEqual(read(p),{})
            self.assertFalse(publish(p,"live",{"v":float("nan")}))
            self.assertFalse(publish(p,"live",{"v":"X"*9000}))

    def test_render_missing_and_live(self):
        try:
            from tft_preview import dashboard,boot,shutdown_screen,load_logo,TFT
        except ImportError:self.skipTest("Pillow/Numpy unavailable")
        logo=load_logo()
        a=dashboard(logo=logo,data={})
        b=dashboard(logo=logo,data=dict(phase="live",capture=15,ai=14.9,ai_mode="mesh",
              pin="123456",recording=True,record_elapsed=7,ram=900,ram_total=16000,
              temp=43,cpu=25,resolution=[3840,2160],fps=15))
        for im in (a,b,boot(1,logo,False),shutdown_screen(.5,logo,False,"Poweroff requested")):
            self.assertEqual(im.size,(320,240))
        class Mock(TFT):
            def __init__(self):pass
            def push(self,im,box):pass
        t=Mock()
        self.assertEqual(t.update(a,None),153600)
        self.assertEqual(t.update(a,a),0)
        self.assertGreater(t.update(b,a),0)

    def test_recording_pulse_follows_fresh_lease_clock(self):
        try:
            from tft_preview import dashboard,load_logo
            from tft_live import live_state
        except ImportError:self.skipTest("Pillow/Numpy unavailable")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"status.json";logo=load_logo()
            start=time.monotonic()
            self.assertTrue(publish(p,"live",dict(recording=True,record_since=start)))
            def frame(offset):
                return dashboard(logo=logo,data=live_state(p,start+offset))
            red,white=frame(.1),frame(1.1)
            self.assertEqual(red.getpixel((0,0)),(194,22,45))
            self.assertEqual(frame(2.1).getpixel((0,0)),red.getpixel((0,0)))
            self.assertEqual(white.getpixel((12,60)),(255,255,255))
            self.assertNotEqual(red.getpixel((12,60)),white.getpixel((12,60)))
            self.assertEqual(red.crop((13,184,308,215)).tobytes(),white.crop((13,184,308,215)).tobytes())
            self.assertEqual(frame(6.1).getpixel((0,0)),white.getpixel((0,0)))
            self.assertTrue(publish(p,"live",dict(recording=False,record_since=None)))
            self.assertEqual(frame(2.1).getpixel((0,0)),white.getpixel((0,0)))
