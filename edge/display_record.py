"""Archive exactly the composed video canvas on the laptop, without re-rendering."""
import csv
from record_session import MJPEGMatroska, sync_close, utc

class DisplayArchive:
    def __init__(self,folder,seconds,width=1280,height=720,fps=15):
        self.root=folder/"display";self.root.mkdir()
        self.seconds=seconds;self.width=width;self.height=height;self.fps=fps;self.first=None;self.last=None;self.last_id=None
        self.bucket=None;self.video=None;self.index=None;self.count=0;self.gaps=0
    def close_part(self):
        if self.video is None:return
        try:self.video.close()
        finally:sync_close(self.index)
        self.part.rename(self.part.with_name(self.part.name.removesuffix(".partial")))
        self.video=None;self.index=None
    def write(self,frame_id,sensor_ns,jpeg):
        if self.last is not None and (sensor_ns<=self.last or frame_id<=self.last_id):return False
        if not jpeg.startswith(b"\xff\xd8") or not jpeg.endswith(b"\xff\xd9"):raise ValueError("Invalid display JPEG")
        if self.first is None:self.first=sensor_ns
        bucket=(sensor_ns-self.first)//(self.seconds*1_000_000_000)
        if bucket!=self.bucket:
            self.close_part();self.bucket=bucket
            self.part=self.root/f"part_{bucket+1:04d}.partial";self.part.mkdir()
            self.video=MJPEGMatroska(self.part/"display_preview.mkv",self.width,self.height,self.fps)
            self.index=(self.part/"frames.csv").open("x",newline="",encoding="utf-8",buffering=1)
            self.writer=csv.writer(self.index);self.writer.writerow(["frame_id","sensor_ns","pts_ms","jpeg_offset","jpeg_bytes","source_id_gap","received_utc"])
        offset,ms=self.video.write(jpeg,sensor_ns)
        gap=max(0,frame_id-self.last_id-1) if self.last_id is not None else 0
        self.writer.writerow([frame_id,sensor_ns,ms,offset,len(jpeg),gap,utc()])
        self.last=sensor_ns;self.last_id=frame_id;self.count+=1;self.gaps+=gap
        return True
    def close(self):self.close_part()
