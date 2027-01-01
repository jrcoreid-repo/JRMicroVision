import time,unittest
from qt_compat import QtWidgets,QtGui
from protocol import Packet
from network import Decoded
from render import Composer,Layers
class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    def test_draw_and_clean_same_frame(self):
        image=QtGui.QImage(1280,720,QtGui.QImage.Format_RGB32);image.fill(QtGui.QColor("#263238"))
        face={"track_id":1,"box":[.2,.2,.6,.6],"mesh_status":"ok","mesh":[[.4,.4]]*468}
        pkt=Packet(10,100,b"",{"faces":[face]},time.monotonic())
        clean=Composer().compose(Decoded(pkt,image),Layers(False,False,False,False))
        draw=Composer().compose(Decoded(pkt,image),Layers())
        self.assertEqual(clean.image.pixel(512,288),image.pixel(512,288))
        self.assertNotEqual(draw.image.pixel(512,288),image.pixel(512,288))
    def test_heatmap_guard(self):
        image=QtGui.QImage(640,360,QtGui.QImage.Format_RGB32);image.fill(QtGui.QColor("#263238"))
        pkt=Packet(10,100,b"",None,time.monotonic());c=Composer()
        a=c.compose(Decoded(pkt,image),Layers(heat=True),({"frame_id":10,"grid":[[.4]]},10),10.2)
        b=c.compose(Decoded(pkt,image),Layers(heat=True),({"frame_id":11,"grid":[[.4]]},10),10.2)
        self.assertTrue(a.heat_applied);self.assertFalse(b.heat_applied)
        self.assertNotEqual(a.image.pixel(0,0),image.pixel(0,0));self.assertEqual(b.image.pixel(0,0),image.pixel(0,0))
