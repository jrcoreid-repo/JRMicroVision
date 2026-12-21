"""Limit observations to a stable subset of anonymous geometric tracks."""
from .tracker import area

class FocusSelector:
    """Keep selected IDs through brief occlusions; prefer large visible bodies.

    Limits rendered/analyzed tracks, not the detector's total inference set.
    No face recognition is used. Lock mode never replaces a selected ID.
    """
    def __init__(self, limit=4, grace_frames=36, lock=False):
        if limit<0 or grace_frames<0:
            raise ValueError("Focus limit and grace must be non-negative")
        self.limit=limit
        self.grace=grace_frames
        self.lock=lock
        self.selected={}

    def update(self, tracks, frame):
        if self.limit==0:
            return list(tracks)
        visible={t.id:t for t in tracks}
        for id_ in list(self.selected):
            if id_ in visible:
                self.selected[id_]=frame
            elif not self.lock and frame-self.selected[id_]>self.grace:
                del self.selected[id_]
        candidates=[t for t in tracks if t.id not in self.selected]
        # Image bbox area is a ranking proxy, not measured physical distance.
        candidates.sort(key=lambda t:(-area(t.detection.box)*t.detection.confidence,t.id))
        for t in candidates[:max(0,self.limit-len(self.selected))]:
            self.selected[t.id]=frame
        return sorted((visible[id_] for id_ in self.selected if id_ in visible),key=lambda t:t.id)
