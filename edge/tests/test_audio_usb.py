import tempfile
import unittest
from pathlib import Path
import numpy as np
from audio_usb import discover,envelope,WINDOW,BINS

class AudioUSBTests(unittest.TestCase):
    def test_envelope_silence_and_level(self):
        zero=envelope(bytes(WINDOW*2))
        self.assertIsNone(zero["rms_dbfs"])
        self.assertIsNone(zero["peak_dbfs"])
        self.assertEqual(len(zero["bins"]),BINS)
        x=np.full(WINDOW,16384,dtype="<i2")
        value=envelope(x.tobytes())
        self.assertEqual(value["rms_dbfs"],-6.02)
        self.assertEqual(value["peak_dbfs"],-6.02)
        self.assertEqual(value["bins"][0],[.5,.5])
        with self.assertRaises(ValueError):envelope(b"bad")
    def test_usb_vidpid_discovery_after_port_change(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);sys=root/"sound";proc=root/"proc";dev=root/"dev"
            sys.mkdir();proc.mkdir();dev.mkdir()
            def card(n,ident,vid="1b3f",pid="2008"):
                name=f"card{n}";entry=sys/name;entry.mkdir()
                usb=root/f"usb-{n}";usb.mkdir();(usb/"idVendor").write_text(vid);(usb/"idProduct").write_text(pid)
                interface=usb/"interface";interface.mkdir();(entry/"device").symlink_to(interface)
                (proc/name).mkdir();(proc/name/"id").write_text(ident)
                (dev/f"pcmC{n}D0c").touch()
            card(0,"Wrong","0000");card(3,"Device")
            self.assertEqual(discover(sys,proc,dev),"hw:CARD=Device,DEV=0")
            # card number changes, same USB identity
            (dev/"pcmC3D0c").unlink();card(5,"Device2")
            self.assertEqual(discover(sys,proc,dev),"hw:CARD=Device2,DEV=0")
            card(6,"OtherSame")
            self.assertIsNone(discover(sys,proc,dev))
