import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

try:
    from oled_ui import screen, choose_page
except ImportError:
    screen=choose_page=None

@unittest.skipIf(screen is None,"Pillow not installed")
class OledUITests(unittest.TestCase):
    def test_render_all_pages(self):
        sample={"capture":15.0,"ai":14.9,"cpu":22.0,"temp":44.0,
                "archive":10.0,"recording":True,
                "ethernet":{"available":True,"tx_bps":20e6,"rx_bps":150e3}}
        images=[]
        for page in ("boot","pair","system","network","record","stop","stale"):
            for data in ({},sample):
                im=screen(page,"000123","10.77.0.2",data)
                self.assertEqual(im.mode,"1")
                self.assertEqual(im.size,(128,64))
                self.assertEqual(len(im.tobytes()),1024)
                self.assertGreater(sum(im.tobytes()),0)
            images.append(im.tobytes())
        self.assertEqual(len(set(images)),7)

    def test_rotation_and_stale_priority(self):
        self.assertEqual(choose_page(0,False,{},False),"boot")
        self.assertEqual(choose_page(0,False,{},True),"stale")
        self.assertEqual(choose_page(0,True,{},True),"pair")
        self.assertEqual(choose_page(12,True,{},True),"system")
        self.assertEqual(choose_page(15,True,{},True),"network")
        self.assertEqual(choose_page(0,True,{"recording":True},True),"record")

    def test_pin_and_real_network_values(self):
        a=screen("pair","000123","10.77.0.2",{})
        b=screen("pair","100123","10.77.0.2",{})
        self.assertNotEqual(a.tobytes(),b.tobytes())
        missing=screen("network",None,"10.77.0.2",{"ethernet":{"available":False}})
        known=screen("network",None,"10.77.0.2",{"ethernet":{"available":True,"tx_bps":10e6,"rx_bps":1000}})
        self.assertNotEqual(missing.tobytes(),known.tobytes())
