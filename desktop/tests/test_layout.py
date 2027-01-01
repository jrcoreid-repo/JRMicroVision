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
        self.assertEqual(w.power.text(),"jrcore-edgeAI Shutdown")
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

    def test_network_indicator_and_stale_rate(self):
        w=Window("http://10.77.0.2:8000",Path.home())
        w.timer.stop();w.resize(820,580);w.show();self.settle()
        self.assertEqual(w.width(),820)
        self.assertEqual(w.traffic_lamps["tx"].text(),"TX")
        self.assertEqual(w.traffic_lamps["rx"].text(),"RX")
        self.assertEqual(w.traffic_lamps["tx"].width(),27)
        self.assertIn("background:",w.traffic_lamps["tx"].styleSheet())
        self.assertEqual(w.net_rate.text(),"—")
        status={"sample_monotonic_s":10,"system":{"ethernet":{"interface":"eth0","source":"linux_netdev_bytes","available":True,"tx_bps":18000000,"rx_bps":300000}}}
        w.update_net_rate((status,100.),100.)
        self.assertEqual(w.net_rate.text(),"18.3 Mbps")
        self.assertIn("300.0 Kbps",w.net_rate.toolTip())
        # A repeatedly fetched but unchanged server sample is stale.
        w.update_net_rate((status,104.),104.)
        self.assertEqual(w.net_rate.text(),"—")
        w.update_net_rate((dict(status,sample_monotonic_s=11),105.),105.)
        self.assertEqual(w.net_rate.text(),"18.3 Mbps")
        w.update_net_rate((status,105.),109.)
        self.assertEqual(w.net_rate.text(),"—")
        w.close()

    def test_finalization_banner_and_terminal_states(self):
        w=Window("http://10.77.0.2:8000",Path.home())
        w.timer.stop();w.resize(820,580);w.show();self.settle()
        self.assertFalse(w.session_feedback.isVisible())
        state={"state":"stopping","remaining_events":8,"frames":100,"finalize_started_s":10.}
        w.update_session_feedback(state,15.);self.settle()
        self.assertEqual(w.width(),820)
        self.assertTrue(w.session_feedback.isVisible());self.assertTrue(w.feedback_progress.isVisible())
        self.assertEqual(w.feedback_title.text(),"Finishing recording…")
        self.assertIn("8 buffered",w.feedback_detail.toolTip());self.assertEqual(w.feedback_elapsed.text(),"00:05")
        self.assertFalse(w.open_folder.isVisible());self.assertEqual(w.rec.text(),"Saving…")
        for phase,title in (("saving","Saving source files…"),("exporting","Exporting log CSV…"),("sampling","Exporting face crops…"),("rendering","Rendering annotated MP4…")):
            w.update_session_feedback(dict(state,state=phase,detail="Segment 1/2"),16.)
            self.assertEqual(w.feedback_title.text(),title)
        complete=dict(state,state="complete",message="Session saved",folder="/tmp/session",csv_saved=True,face_samples=5,render_saved=True,finalize_finished_s=17.)
        w.update_session_feedback(complete,25.);self.settle()
        self.assertEqual(w.feedback_title.text(),"Session saved");self.assertEqual(w.feedback_elapsed.text(),"00:07")
        self.assertTrue(w.open_folder.isVisible());self.assertFalse(w.feedback_progress.isVisible())
        self.assertIn("CSV logs saved",w.feedback_detail.toolTip())
        self.assertEqual(w.rec.text(),"Start recording")
        w.update_session_feedback(dict(complete,message="Disk reserve reached; archives saved."),25.)
        self.assertEqual(w.feedback_title.text(),"Session saved with warnings")
        w.update_session_feedback(dict(complete,state="error",raw_saved=True,message="Disk full"),25.)
        self.assertEqual(w.feedback_title.text(),"Export failed");self.assertIn("Source video and CSV saved",w.feedback_detail.toolTip())
        w.update_session_feedback(dict(complete,state="error",raw_saved=False,csv_saved=False,message="Network error"),25.)
        self.assertEqual(w.feedback_title.text(),"Recording failed")
        w.close()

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
