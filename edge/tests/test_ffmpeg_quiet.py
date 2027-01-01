import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from export_session import run_ffmpeg_quiet


class FFmpegQuietTests(unittest.TestCase):
    def test_windows_no_console(self):
        with patch("export_session.sys.platform","win32"), patch.object(subprocess,"CREATE_NO_WINDOW",0x08000000,create=True), patch("export_session.subprocess.run") as run:
            run_ffmpeg_quiet(["ffmpeg","-version"])
            kwargs=run.call_args.kwargs
            self.assertEqual(kwargs["creationflags"],0x08000000)
            self.assertEqual(kwargs["stdin"],subprocess.DEVNULL)
            self.assertEqual(kwargs["stdout"],subprocess.DEVNULL)
            self.assertEqual(kwargs["stderr"],subprocess.PIPE)
            self.assertTrue(kwargs["check"])
    def test_non_windows(self):
        with patch("export_session.sys.platform","linux"), patch("export_session.subprocess.run") as run:
            run_ffmpeg_quiet(["ffmpeg","-version"])
            self.assertNotIn("creationflags",run.call_args.kwargs)
    def test_error_is_visible_to_recorder(self):
        with patch("export_session.subprocess.run",side_effect=subprocess.CalledProcessError(1,["ffmpeg"],stderr=b"encoder unavailable")):
            with self.assertRaisesRegex(RuntimeError,"encoder unavailable"):
                run_ffmpeg_quiet(["ffmpeg","-version"])
