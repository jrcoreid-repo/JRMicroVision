import unittest
from pathlib import Path
from qt_compat import QtWidgets
from app import Window
from audio_panel import AudioPanel,normalize_snapshot

class AudioPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    def test_validate_bounded_real_snapshot(self):
        valid=dict(sample_rate=48000,channels=1,bins=[(-.5,.2),(-.3,.8)],rms_dbfs=-18,peak_dbfs=-2)
        self.assertIsNotNone(normalize_snapshot(valid))
        self.assertIsNone(normalize_snapshot({**valid,"bins":[(0,0)]*129}))
        self.assertIsNone(normalize_snapshot({**valid,"rms_dbfs":float("nan")}))
        self.assertIsNone(normalize_snapshot({**valid,"bins":[(-2,1)]}))
        self.assertIsNone(normalize_snapshot({**valid,"peak_dbfs":1}))
        self.assertIsNone(normalize_snapshot({**valid,"rms_dbfs":-1}))
        self.assertIsNone(normalize_snapshot(None))
        p=AudioPanel();p.resize(700,49);p.show();self.app.processEvents()
        self.assertIsNone(p.snapshot)
        p.set_snapshot(valid);self.app.processEvents()
        self.assertIn("live",p.accessibleName());self.assertFalse(p.grab().isNull())
        p.set_snapshot(None);self.app.processEvents()
        self.assertIsNone(p.snapshot);self.assertIn("no audio stream",p.accessibleName())
        p.close()
    def test_panel_is_below_camera_and_stays_idle(self):
        w=Window("http://10.77.0.2:8000",Path.home());w.timer.stop();w.resize(1360,820);w.show()
        for _ in range(6):self.app.processEvents()
        self.assertIs(w.audio_panel.parent(),w.video.parent())
        self.assertIs(w.video_stack.parent(),w.camera_panel)
        self.assertIs(w.audio_settings.parent(),w.camera_tools)
        self.assertFalse(w.audio_settings.icon().isNull())
        self.assertLess(w.camera_settings.geometry().right(),w.audio_settings.geometry().left())
        self.assertEqual(w.audio_panel.height(),49)
        self.assertFalse(w.audio_panel.findChildren(QtWidgets.QPushButton))
        emitted=[];w.audio_settings.clicked.disconnect(w.open_audio_settings);w.audio_settings.clicked.connect(lambda:emitted.append(True))
        w.audio_settings.click();self.assertEqual(emitted,[True])
        self.assertGreater(w.audio_panel.geometry().top(),w.video.geometry().bottom())
        self.assertIsNone(w.audio_panel.snapshot)
        w.close()

    def test_gain_controls_honestly_unavailable(self):
        from audio_panel import AudioSettingsDialog
        dialog=AudioSettingsDialog()
        self.assertFalse(dialog.gain.isEnabled())
        self.assertFalse(dialog.apply.isEnabled())
        self.assertFalse(dialog.reset.isEnabled())
        self.assertIn("not available",dialog.status.text())
        dialog.close()
