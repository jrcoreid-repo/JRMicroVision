import csv,json,tempfile,unittest,wave,struct,gzip
from pathlib import Path
from classroom_timeline import Timeline, NS
from export_session import LABELS

class MinuteTests(unittest.TestCase):
    def test_minute_coverage_weighted_expression_pcm_and_gain(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);part=root/"part_0001";part.mkdir();data=root/"data";data.mkdir()
            report=root/"report";report.mkdir();(report/"charts").mkdir()
            start=10*NS;end=start+125*NS
            (data/"frames.csv").write_text("sensor_ns\n"+ "\n".join(map(str,[start,start+60*NS,end]))+"\n")
            t=Timeline(start,end,10)
            def expr(track,key):
                return dict(sensor_ns=start+NS,track_id=track,**{x:float(x==key) for x in LABELS})
            for _ in range(9):t.expression(expr("1","Happy"))
            t.expression(expr("2","Neutral"))
            t.observation(dict(sensor_ns=start+NS,face_count=2,pose_count=1))
            t.movement(dict(sensor_ns=start+60*NS,changed_fraction=.25),[.2]*576)
            # One-second audio crosses minute boundary; half of samples in each minute.
            with wave.open(str(part/"audio.wav"),"wb") as f:
                f.setnchannels(1);f.setsampwidth(2);f.setframerate(8000);f.writeframes(struct.pack("<8000h",*([8192]*4000+[0]*4000)))
            (part/"audio.json").write_text(json.dumps({"clock":"camera_sensor_ns","start_sensor_ns":start+59_500_000_000}))
            (part/"audio_controls.csv").write_text(f"sensor_ns,input_gain_db,software_gain_db,status\n{start+NS},3,,applied\n{start+2*NS},6,,requested\n")
            stats,body=t.finish(root,{"parts":[{"name":"part_0001"}]},report)
            self.assertEqual(stats["minute_bins"],3);self.assertEqual(stats["confirmed_gain_events"],1)
            with (report/"classroom_minutes.csv").open() as f:r=list(csv.DictReader(f))
            self.assertEqual(float(r[0]["mean_visual_score_happy"]),.5);self.assertEqual(float(r[0]["mean_visual_score_neutral"]),.5)
            self.assertEqual(r[0]["expression_samples"],"10");self.assertEqual(r[0]["expression_temp_tracks"],"2")
            self.assertEqual(r[1]["mean_visual_score_happy"],"");self.assertEqual(float(r[1]["mean_changed_pixels_pct"]),25)
            self.assertEqual(r[0]["audio_scalar_samples"],"4000");self.assertEqual(r[1]["audio_scalar_samples"],"4000")
            self.assertAlmostEqual(float(r[0]["audio_rms_dbfs"]),-12.0412,places=3)
            self.assertEqual(r[1]["audio_rms_dbfs"],"");self.assertEqual(r[2]["audio_scalar_samples"],"0")
            with (report/"audio_levels.csv").open() as f:a=list(csv.DictReader(f))
            self.assertEqual([x["silence"] for x in a],["0","1"]);self.assertEqual([x["sample_frames"] for x in a],["4000","4000"])
            with gzip.open(report/"spatial_motion_minutes.csv.gz","rt") as f:grids=list(csv.DictReader(f))
            self.assertEqual(grids[0]["cell_0_0"],"");self.assertEqual(float(grids[1]["cell_0_0"]),.2)
            self.assertTrue((report/"charts/spatial_minute_0002.svg").is_file())
            self.assertTrue((report/"charts/audio_levels.svg").is_file())
            self.assertIn("audio_gain.csv",body)
    def test_no_audio_has_no_fake_rows(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);part=root/"part_0001";part.mkdir()
            report=root/"report";report.mkdir();(report/"charts").mkdir()
            t=Timeline(0,NS,10)
            stats,_=t.finish(root,{"parts":[{"name":"part_0001"}]},report)
            self.assertEqual(stats["audio_segments"],[])
            with (report/"audio_levels.csv").open() as f:self.assertEqual(list(csv.DictReader(f)),[])
            self.assertIn("No recorded waveform",(report/"charts/audio_waveform.svg").read_text())
