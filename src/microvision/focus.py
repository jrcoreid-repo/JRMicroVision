"""Limit observations to a stable subset of anonymous geometric tracks."""
from .tracker import area

class FocusSelector:
    """Fixed display slots; missing observations never change slot positions.

    Selected IDs can be replaced after grace only if a new candidate exists.
    Lock mode never replaces a selected ID. All-track mode still reserves four
    stable HUD slots but passes every detected track to the analysis.
    """
    def __init__(self, limit=4, grace_frames=36, lock=False, min_hits=1):
        if limit<0 or grace_frames<0:
            raise ValueError("Focus limit and grace must be non-negative")
        self.limit=limit
        self.grace=grace_frames
        self.lock=lock
        self.min_hits=max(1,min_hits)
        self.selected={}
        self.slots=[None]*(limit or 4)

    def update(self, tracks, frame):
        visible={t.id:t for t in tracks}
        for id_ in self.selected:
            if id_ in visible:
                self.selected[id_]=frame
        # Fill initially empty slots before replacing a truly missing ID.
        available=[i for i,id_ in enumerate(self.slots) if id_ is None]
        if not self.lock:
            available.extend(i for i,id_ in enumerate(self.slots)
                if id_ is not None and id_ not in visible
                and frame-self.selected[id_]>self.grace)
        candidates=[t for t in tracks if t.id not in self.selected and getattr(t,'consecutive_hits',1)>=self.min_hits]
        candidates.sort(key=lambda t:(-area(t.detection.box)*(t.detection.confidence if t.detection.confidence is not None else 1.),t.id))
        picked=sorted(candidates[:len(available)],key=lambda t:t.id)
        for i,t in zip(available,picked):
            previous=self.slots[i]
            if previous is not None:
                del self.selected[previous]
            self.slots[i]=t.id
            self.selected[t.id]=frame
        if self.limit==0:
            return sorted(tracks,key=lambda t:t.id)
        return sorted((visible[id_] for id_ in self.selected if id_ in visible),key=lambda t:t.id)
