import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from qt_compat import QtWidgets
from app import Window
from protocol import Latest
from network import ShutdownAttempt,ShutdownResult

class ShutdownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    def setUp(self):
        self.w=Window("http://10.77.0.2:8000",Path.home())
        self.w.timer.stop()
        self.w.client=SimpleNamespace(url="http://10.77.0.2:8000",token="fake")
        self.w.safe_shutdown=True
    def tearDown(self):
        self.w.shutdown_job=None;self.w.shutdown_waiting=False;self.w.recorder=None
        self.w.close()
    def test_confirm_cancel_does_not_send(self):
        with patch.object(QtWidgets.QMessageBox,"question",return_value=QtWidgets.QMessageBox.No) as confirm,patch("app.ShutdownAttempt") as attempt:
            self.w.request_shutdown();attempt.assert_not_called()
            self.assertEqual(confirm.call_args.args[1],"jrcore-edgeAI Shutdown")
            message=confirm.call_args.args[2]
            self.assertIn("power off the jrcore-edgeai device",message.lower())
            self.assertIn("MicroVision stays open on this laptop.",message)
            self.assertIn("does not shut down jrcore-edgeAI.",message)
            self.assertNotRegex(message,r"(?i)\b(?:pi|raspberry pi|edge)\b(?!AI)")
            self.assertFalse(self.w.shutdown_waiting)
    def test_finalize_before_request(self):
        r=Mock();r.thread.is_alive.return_value=True
        self.w.recorder=r
        with patch.object(QtWidgets.QMessageBox,"question",return_value=QtWidgets.QMessageBox.Yes),patch("app.ShutdownAttempt") as attempt:
            self.w.request_shutdown()
            r.stop_recording.assert_called_once();attempt.assert_not_called()
            self.w.poll_shutdown(True);attempt.assert_not_called()
            r.snapshot.return_value={"state":"complete","message":"Session saved"}
            attempt.return_value.result=Latest()
            self.w.poll_shutdown(False);attempt.assert_called_once_with(self.w.client)
    def test_save_failure_prevents_automatic_poweroff(self):
        r=Mock();r.snapshot.return_value={"state":"error","message":"disk error"}
        self.w.recorder=r;self.w.shutdown_waiting=True
        with patch("app.ShutdownAttempt") as attempt:
            self.w.poll_shutdown(False);attempt.assert_not_called()
        self.assertFalse(self.w.shutdown_waiting)
    def test_ack_not_claimed_as_powered_off(self):
        job=SimpleNamespace(result=Latest());job.result.put(ShutdownResult(True,"Poweroff queued."))
        self.w.shutdown_job=job;self.w.poll_shutdown(False)
        self.assertIsNone(self.w.client);self.assertEqual(self.w.connection.text(),"POWEROFF QUEUED")
    def test_single_explicit_command(self):
        with patch("network.EdgeClient") as client:
            client.return_value.post.return_value={"state":"queued"}
            attempt=ShutdownAttempt(self.w.client);attempt.thread.join(2)
            self.assertTrue(attempt.result.get()[1].accepted)
            client.return_value.post.assert_called_once_with("/control/shutdown",{"confirm":"poweroff"})

