import hashlib
import time
import unittest
from pathlib import Path
from qt_compat import Qt,QtWidgets,QtGui,QtCore
from app import Window,RecordingDialog,SavingDialog
import brand
import standby_brand
from types import SimpleNamespace
from widgets import VideoWidget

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

    def test_standby_artwork_link_states_and_animation(self):
        self.assertEqual(hashlib.sha256(standby_brand.original_bytes()).hexdigest(),
                         "8b6d48dde2e61de02e00815e1556fa957fe388e14fabc889528973c6fb8f6b44")
        art=standby_brand.link_image()
        self.assertEqual((art.width(),art.height()),(1024,1017))
        self.assertTrue(art.hasAlphaChannel())
        w=Window("http://10.77.0.2:8000",Path.home())
        w.timer.stop();w.resize(820,580);w.show();self.settle()
        self.assertEqual(w.video.link_state,"waiting")
        self.assertFalse(w.video.link_timer.isActive())
        self.assertEqual(w.video.accessibleName(),"WAITING FOR jrcore-edgeAI LINK")
        w.pair_job=object();w.update_video_link_state(False)
        self.assertEqual(w.video.link_state,"connecting");self.assertTrue(w.video.link_timer.isActive())
        w.pair_job=None;w.client=SimpleNamespace()
        w.update_video_link_state(True,("live","Connected"))
        self.assertEqual(w.video.link_state,"live");self.assertFalse(w.video.link_timer.isActive())
        w.update_video_link_state(False,("stale","Waiting for live frames"))
        self.assertEqual(w.video.link_state,"reconnecting");self.assertTrue(w.video.link_timer.isActive())
        w.toggle_fullscreen();self.settle()
        self.assertEqual(w.fs_video.link_state,"reconnecting")
        w.update_video_link_state(False,("auth","Pair again"))
        self.assertEqual(w.fs_video.link_state,"auth");self.assertFalse(w.fs_video.link_timer.isActive())
        w.fs_dialog.close();self.settle()
        w.disconnect();self.assertEqual(w.video.link_state,"waiting")
        self.assertFalse(w.video.link_timer.isActive())
        w.close()

        # Passing a live frame stops the standby animation; a video paint never
        # calls the presented-frame callback when merely drawing standby art.
        painted=[];video=VideoWidget(painted.append);video.resize(350,180);video.show()
        video.set_link_state("reconnecting");self.settle()
        self.assertTrue(video.link_timer.isActive());self.assertEqual(painted,[])
        frame=SimpleNamespace(image=QtGui.QImage(160,90,QtGui.QImage.Format_RGB32))
        frame.image.fill(Qt.black);video.set_frame(frame);self.settle()
        self.assertFalse(video.link_timer.isActive());self.assertIn(frame,painted)
        video.set_frame(None);self.assertTrue(video.link_timer.isActive())
        video.hide();self.assertFalse(video.link_timer.isActive());video.close()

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

    def test_saving_popup_blocks_close_and_shows_real_result(self):
        w=Window("http://10.77.0.2:8000",Path.home());w.timer.stop();w.show()
        popup=SavingDialog(w);popup.show()
        self.assertTrue(callable(popup.done))
        results=[]
        popup.finished.connect(results.append)
        popup.refresh({"state":"sampling","raw_saved":True,"csv_saved":True,"crop_detail":"Segment 2 · 24 crops saved"},"00:03",True)
        self.settle()
        self.assertTrue(popup.isVisible())
        self.assertFalse(popup.done_button.isEnabled())
        self.assertIn("Please do not close",popup.subtitle.text())
        self.assertEqual(popup.rows["raw"][0].text(),"Saved")
        self.assertEqual(popup.rows["crop"][0].text(),"Processing…")
        popup.reject();popup.close();self.assertTrue(popup.isVisible())
        popup.refresh({"state":"complete","message":"Session saved","raw_saved":True,"csv_saved":True,"csv_detail":"Finalizing CSV files","face_samples":24},"00:04",True)
        self.assertTrue(popup.done_button.isEnabled())
        self.assertEqual(popup.rows["crop"][1].text(),"24 crops saved")
        self.assertEqual(popup.rows["csv"][1].text(),"Time-series logs saved")
        popup.done_button.click()
        self.assertFalse(popup.isVisible())
        self.assertEqual(results,[QtWidgets.QDialog.Accepted])
        for close_method in ("escape","close"):
            popup=SavingDialog(w);popup.show()
            popup.refresh({"state":"error","message":"Disk full"},"00:05",False)
            if close_method=="escape":
                event=QtGui.QKeyEvent(QtCore.QEvent.KeyPress,Qt.Key_Escape,Qt.NoModifier)
                self.app.sendEvent(popup,event)
            else:popup.close()
            self.assertFalse(popup.isVisible())
        w.close()
