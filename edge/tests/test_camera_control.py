import json
import multiprocessing as mp
import time
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock
from camera_control import capabilities,defaults,validate,native_controls,CameraRuntime,mock_capabilities,read_state,CameraProfile,parse_command
from shared import Slot,encode_json

class CameraControlTests(unittest.TestCase):
    def test_supported_limits_and_manual_modes(self):
        caps=mock_capabilities(15);settings=defaults(caps)
        self.assertLess(caps["exposure_us"]["max"],66667)
        self.assertEqual(caps["flicker_hz"]["values"],[0,50,60])
        self.assertNotIn("ExposureTime",native_controls(settings))
        self.assertNotIn("ColourGains",native_controls(settings))
        settings.update(auto_exposure=False,exposure_us=20000,gain=2.,auto_white_balance=False,red_gain=1.5,blue_gain=2.,flicker_hz=50)
        native=native_controls(validate(caps,settings),{False:0,True:1})
        self.assertFalse(native["AeEnable"])
        self.assertEqual(native["ExposureTime"],20000)
        self.assertEqual(native["ColourGains"],(1.5,2.))
        self.assertEqual(native["AeFlickerMode"],0)
        auto=native_controls(dict(settings,auto_exposure=True),{False:0,True:1})
        self.assertEqual(auto["AeFlickerPeriod"],10000)
        self.assertNotIn("ExposureValue",native)
        for bad in (dict(settings,exposure_us=999999),dict(settings,gain=float("nan")),dict(settings,brightness=True),
                    dict(settings,FrameDurationLimits=[90000,90000]),dict(settings,flicker_hz=55),dict(settings,exposure_us=1.2)):
            with self.assertRaises(ValueError):validate(caps,bad)

    def test_unsupported_controls_hidden(self):
        caps=capabilities({"Brightness":(-1.,1.,0.),"ExposureTime":(100,100000,10000)},15)
        self.assertEqual(set(caps),{"brightness"})

    def test_runtime_ack_error_and_observed(self):
        ctx=mp.get_context("spawn");commands=Slot(ctx,4096);status=Slot(ctx,16384);apply=Mock()
        caps=mock_capabilities(15)
        runtime=CameraRuntime(commands,status,caps,apply,mock=True,flicker_enums={False:0,True:1})
        self.assertEqual(read_state(status)["revision"],0)
        settings=dict(defaults(caps),brightness=.4)
        commands.put(1,time.monotonic_ns(),encode_json(settings));runtime.poll()
        value=read_state(status)
        self.assertEqual(value["ack_id"],1);self.assertEqual(value["revision"],1);self.assertEqual(value["settings"]["brightness"],.4)
        runtime.publish({"ExposureTime":10000,"AnalogueGain":2.,"ColourGains":(1.5,2.)},12,123,True)
        self.assertEqual(read_state(status)["actual"]["frame_id"],12)
        apply.side_effect=RuntimeError("driver rejected control")
        commands.put(2,time.monotonic_ns(),encode_json(dict(settings,brightness=.7)));runtime.poll()
        value=read_state(status)
        self.assertEqual(value["ack_id"],2);self.assertEqual(value["revision"],1)
        self.assertEqual(value["settings"]["brightness"],.4);self.assertIn("driver rejected",value["error"])

    def test_persistent_profile_temporary_restore_and_invalid(self):
        ctx=mp.get_context("spawn");commands=Slot(ctx,4096);status=Slot(ctx,16384)
        caps=mock_capabilities(15);apply=Mock();context={"model":"mock","width":3840,"height":2160,"fps":15}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"camera.json";profile=CameraProfile(path,context,caps)
            runtime=CameraRuntime(commands,status,caps,apply,mock=True,profile=profile)
            saved=dict(defaults(caps),brightness=.3)
            def send(r,seq,obj):
                commands.put(seq,time.monotonic_ns(),encode_json(obj));r.poll()
                return read_state(status)
            result=send(runtime,1,{"action":"save","settings":saved})
            self.assertTrue(result["profile_saved"]);self.assertTrue(result["profile_matches"])
            self.assertEqual(profile.load(),saved)
            self.assertEqual(path.stat().st_mode & 0o777,0o600)
            temporary=dict(saved,brightness=.8)
            result=send(runtime,2,{"settings":temporary})
            self.assertFalse(result["profile_matches"]);self.assertEqual(profile.load(),saved)
            commands=Slot(ctx,4096)
            runtime=CameraRuntime(commands,status,caps,apply,mock=True,profile=profile)
            self.assertEqual(runtime.settings,saved);self.assertTrue(read_state(status)["profile_loaded"])
            apply.assert_called_with(native_controls(saved))
            with unittest.mock.patch.object(profile,"save",side_effect=OSError("disk full")):
                result=send(runtime,1,{"action":"save","settings":temporary})
                self.assertIn("disk full",result["error"]);self.assertFalse(result["profile_matches"])
            self.assertEqual(profile.load(),saved)
            result=send(runtime,2,{"action":"restore"})
            self.assertFalse(result["profile_saved"]);self.assertFalse(path.exists())
            self.assertEqual(result["settings"],defaults(caps))
            path.write_text("not JSON")
            runtime=CameraRuntime(Slot(ctx,4096),status,caps,apply,mock=True,profile=profile)
            self.assertTrue(read_state(status)["profile_warning"]);self.assertEqual(runtime.settings,defaults(caps))
            self.assertEqual(path.read_text(),"not JSON")
            profile.save(saved)
            wrong=CameraProfile(path,dict(context,fps=10),caps)
            with self.assertRaises(ValueError):wrong.load()
            self.assertEqual(profile.load(),saved)

    def test_persistent_command_allowlist(self):
        caps=mock_capabilities(15)
        self.assertEqual(parse_command(caps,{"action":"restore"}),("restore",defaults(caps)))
        for bad in ({"action":"restore","settings":defaults(caps)},{"action":"delete"},
                    {"action":"save","settings":defaults(caps),"path":"/tmp/x"}):
            with self.assertRaises(ValueError):parse_command(caps,bad)
