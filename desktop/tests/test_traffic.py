import unittest
from network import TrafficActivity,TrafficPulse,format_bps,ethernet_display
from record_session import EdgeClient
from unittest.mock import MagicMock

class TrafficTests(unittest.TestCase):
    def test_event_based_pulse(self):
        p=TrafficPulse()
        self.assertFalse(p.update((0,0),1))
        self.assertTrue(p.update((1,1),1))
        self.assertFalse(p.update((1,1),1.11))
        self.assertFalse(p.update((2,1.12),1.12))
        self.assertTrue(p.update((2,1.12),1.21))
        self.assertFalse(p.update((2,1.12),1.5))
        self.assertFalse(p.update((3,1.3),2))
    def test_exchange_marks_real_completed_send_and_response(self):
        activity=TrafficActivity();c=EdgeClient("http://127.0.0.1:8000","",activity.mark)
        conn=MagicMock();conn.request.side_effect=OSError("offline")
        with self.assertRaises(OSError):c.exchange(conn,"GET","/status",100)
        self.assertEqual(activity.snapshot()["tx"][0],0)
        conn.request.side_effect=None;conn.getresponse.side_effect=OSError("no reply")
        with self.assertRaises(OSError):c.exchange(conn,"GET","/status",100)
        self.assertEqual(activity.snapshot()["tx"][0],1)
        self.assertEqual(activity.snapshot()["rx"][0],0)
        conn.getresponse.side_effect=None
        response=conn.getresponse.return_value.__enter__.return_value;response.status=200;response.read.return_value=b"{}"
        self.assertEqual(c.exchange(conn,"GET","/status",100),b"{}")
        self.assertEqual(activity.snapshot()["rx"][0],1)


    def test_ethernet_display(self):
        self.assertEqual(format_bps(0),"0.0 Kbps")
        self.assertEqual(format_bps(123000),"123.0 Kbps")
        self.assertEqual(format_bps(18000000),"18.0 Mbps")
        self.assertEqual(format_bps(float("nan")),"—")
        self.assertEqual(ethernet_display({"system":{}})[0],"—")
        net={"interface":"eth0","source":"linux_netdev_bytes","available":True,"rx_bps":250000,"tx_bps":18250000}
        status={"system":{"ethernet":net}}
        value,tip=ethernet_display(status)
        self.assertEqual(value,"18.5 Mbps")
        self.assertIn("250.0 Kbps",tip);self.assertIn("18.2 Mbps",tip)
        for bad in (dict(net,available=False,reason="mock"),dict(net,interface="wlan0"),dict(net,rx_bps=-1),dict(net,rx_bps=True)):
            self.assertEqual(ethernet_display({"system":{"ethernet":bad}})[0],"—")
