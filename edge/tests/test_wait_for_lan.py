import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from wait_for_lan import address_ready


class LanReadyTests(unittest.TestCase):
    def test_correct_address(self):
        link=[{"ifname":"eth0","addr_info":[{"family":"inet","local":"10.77.0.2"}]}]
        with patch("wait_for_lan.subprocess.run",return_value=subprocess.CompletedProcess([],0,json.dumps(link),"")) as run:
            self.assertTrue(address_ready("eth0","10.77.0.2","/usr/sbin/ip"))
            self.assertEqual(run.call_args.args[0],["/usr/sbin/ip","-j","-4","addr","show","dev","eth0"])
            self.assertFalse(address_ready("eth0","10.77.0.3","/usr/sbin/ip"))
    def test_unconfigured_and_errors(self):
        for data in ("[]","[{\"addr_info\":[]}]", "not json"):
            with patch("wait_for_lan.subprocess.run",return_value=subprocess.CompletedProcess([],0,data,"")):
                self.assertFalse(address_ready("eth0","10.77.0.2","ip"))
        with patch("wait_for_lan.subprocess.run",side_effect=subprocess.TimeoutExpired("ip",3)):
            self.assertFalse(address_ready("eth0","10.77.0.2","ip"))
