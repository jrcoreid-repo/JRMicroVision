import hashlib
import time
import unittest
from pathlib import Path
from qt_compat import Qt,QtWidgets
from app import Window,RecordingDialog
import brand

class LayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    def settle(self):
        for _ in range(10):
            self.app.processEvents()
            time.sleep(.008)
    def test_responsive_workspace_and_logo(self):
        w=Window("http://10.77.0.2:8000",Path.home())
        w.timer.stop();w.resize(1920,997);w.show();self.settle()
        self.assertEqual(w.splitter.orientation(),Qt.Horizontal)
        self.assertGreaterEqual(w.video.width(),1100)
        self.assertGreaterEqual(w.face_scroll.width(),300)
        self.assertEqual(w.header_mode,0)
        self.assertFalse(w.windowIcon().isNull())
        self.assertFalse(hasattr(w,"logo"))
        self.assertEqual(w.power.text(),"Safe Shutdown")
        self.assertFalse(w.power.isEnabled())
        self.assertIsNot(w.power.parent(),w.rec.parent())
        self.assertIs(w.camera_settings.parent(),w.camera_tools)
        self.assertTrue(all(b.parent() is w.overlay_group for b in w.layers.values()))
        self.assertTrue(all(not b.icon().isNull() for b in (*w.layers.values(),w.camera_settings,w.full,w.rec,w.stop_rec,w.power)))
        self.assertLess(w.overlay_group.geometry().right(),w.camera_tools.geometry().left())
        self.assertEqual(w.notice.toolTip(),"Enter the 6-digit PIN shown on jrcore-edgeAI.")
        self.assertTrue(any(x.text()=="jrcore-edgeAI" for x in w.findChildren(QtWidgets.QLabel)))
        w.resize(820,580);self.settle()
        self.assertEqual(w.splitter.orientation(),Qt.Vertical)
        self.assertEqual(w.header_mode,1)
        self.assertGreaterEqual(w.video.height(),140)
        self.assertGreaterEqual(w.face_scroll.height(),90)
        w.toggle_fullscreen();self.settle()
        self.assertEqual(w.fs_video.size(),w.fs_dialog.size())
        w.fs_dialog.close();self.settle();w.close()

    def test_record_options_face_consent_and_interval(self):
        dialog=RecordingDialog(None,Path.home())
        self.assertFalse(dialog.face_consent.isChecked())
        self.assertEqual(dialog.options().face_interval,0)
        if dialog.face_consent.isEnabled():
            dialog.face_consent.setChecked(True)
            self.assertTrue(dialog.photos.isEnabled())
            self.assertEqual(dialog.options().face_interval,5)
            dialog.photos.setCurrentIndex(1)
            self.assertEqual(dialog.options().face_interval,10)
            dialog.face_consent.setChecked(False)
            self.assertEqual(dialog.options().face_interval,0)
        dialog.close()
