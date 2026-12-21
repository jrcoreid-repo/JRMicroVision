"""Individual motion history and aggregate observations; no emotion inference."""
from collections import deque
import math
import numpy as np

class IndividualHistory:
    def __init__(self, frames):
        self.frames=max(2,frames)
        self.series={}
        self.summary={}

    def update(self, frame, tracks, heads, threshold):
        active={t.id:t for t in tracks}
        for id_, history in list(self.series.items()):
            if id_ not in active:
                history.append((frame,None))
            while history and history[0][0] <= frame-self.frames:
                history.popleft()
            if not history or (id_ not in active and all(x[1] is None for x in history)):
                self.series.pop(id_,None)
        for t in tracks:
            d=t.detection
            m=t.motion if t.motion is not None and math.isfinite(t.motion) else None
            self.series.setdefault(t.id,deque(maxlen=self.frames)).append((frame,m))
            for_head=heads.get(t.id)
            visible=int(np.sum(d.scores[:17]>=threshold))
            stats=self.summary.setdefault(t.id,{"frames":0,"motion":[],"head":[],"visible":[],"conf":[]})
            stats["frames"]+=1
            if m is not None:stats["motion"].append(m)
            if for_head is not None and for_head["roll"] is not None:stats["head"].append(for_head["roll"])
            stats["visible"].append(visible)
            stats["conf"].append(d.confidence)

    def get(self,id_):
        return [v for _,v in self.series.get(id_,[])]

    def rows(self):
        def med(xs):return float(np.median(xs)) if xs else None
        for id_,stats in sorted(self.summary.items()):
            yield {"track_id":id_,"observed_frames":stats["frames"],
                   "median_relative_pose_motion_per_s":med(stats["motion"]),
                   "median_visible_body_keypoints":med(stats["visible"]),
                   "median_visible_keypoint_confidence":med(stats["conf"]),
                   "median_2d_head_roll_deg":med(stats["head"]),
                   "head_roll_available_frames":len(stats["head"])}
