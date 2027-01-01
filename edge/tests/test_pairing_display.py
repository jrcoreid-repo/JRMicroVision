import sys
import tempfile
import unittest
import threading
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from session_control import Pairing,Lease
from display_record import DisplayArchive

class ControlTests(unittest.TestCase):
    def test_pin_rate_limit(self):
        t=[0];p=Pairing("000123","secret",lambda:t[0])
        for _ in range(5):self.assertEqual(p.attempt("wrong")[0],401)
        self.assertEqual(p.attempt("000123")[0],429)
        t[0]=60
        self.assertEqual(p.attempt("000123"),(200,"secret"))
    def test_lease(self):
        t=[0];gate=threading.Event();l=Lease(gate,lambda:t[0],20)
        key=l.begin();self.assertTrue(gate.is_set());self.assertIsNone(l.begin())
        t[0]=19;self.assertTrue(l.renew(key));t[0]=38;self.assertTrue(l.active())
        t[0]=39;self.assertFalse(l.active());self.assertFalse(gate.is_set())
    def test_display_rotation(self):
        with tempfile.TemporaryDirectory() as d:
            a=DisplayArchive(Path(d),5);j=b"\xff\xd8sample\xff\xd9"
            self.assertTrue(a.write(1,100_000_000,j))
            self.assertFalse(a.write(1,100_000_000,j))
            self.assertTrue(a.write(3,200_000_000,j))
            self.assertTrue(a.write(4,5_200_000_000,j))
            a.close();self.assertEqual(a.count,3);self.assertEqual(a.gaps,1)
            self.assertTrue((Path(d)/"display/part_0002/display_preview.mkv").is_file())
