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


class ForegroundFocusSelector(FocusSelector):
    """Delay initial slot assignment to rank persistent, large, confident boxes.

    Area is the primary signal; detector confidence only mildly weights it.
    A brief detection gap at selection must not let a background box jump ahead.
    """
    def __init__(self,limit=4,grace_frames=60,lock=True,min_hits=3,warmup_frames=30,recent_frames=10,min_confidence=0.):
        super().__init__(limit,grace_frames,lock,min_hits)
        self.warmup=max(1,warmup_frames)
        self.recent=max(1,recent_frames)
        self.min_confidence=min_confidence
        self.samples={}
        self.scores={}
        self.start=None
        self.initializing=True

    def update(self,tracks,frame):
        import numpy as np
        if self.start is None:self.start=frame
        visible={t.id:t for t in tracks}
        for t in tracks:
            confidence=t.detection.confidence
            # Real scored detector output is expected. Unknown scores are
            # excluded rather than silently equal to 100% confidence.
            if confidence is None or confidence<self.min_confidence:continue
            self.samples.setdefault(t.id,[]).append((frame,area(t.detection.box)*np.sqrt(confidence)))
        cutoff=frame-self.warmup+1
        self.samples={id_:[(fi,v) for fi,v in obs if fi>=cutoff] for id_,obs in self.samples.items()}
        self.samples={id_:obs for id_,obs in self.samples.items() if obs}
        window=min(frame-self.start+1,self.warmup)
        self.scores={id_:float(np.median([v for _,v in obs])*(.7+.3*len(obs)/window))
                     for id_,obs in self.samples.items()}
        if window<self.warmup:
            self.initializing=True
            return []
        self.initializing=False
        for id_ in self.selected:
            if id_ in visible:self.selected[id_]=frame
        available=[i for i,id_ in enumerate(self.slots) if id_ is None]
        if not self.lock:
            available.extend(i for i,id_ in enumerate(self.slots) if id_ is not None and
                             id_ not in visible and frame-self.selected[id_]>self.grace)
        candidates=[id_ for id_,obs in self.samples.items() if id_ not in self.selected
                    and len(obs)>=self.min_hits and frame-obs[-1][0]<=self.recent]
        candidates.sort(key=lambda id_:(-self.scores[id_],id_))
        for i,id_ in zip(available,sorted(candidates[:len(available)])):
            old=self.slots[i]
            if old is not None:del self.selected[old]
            self.slots[i]=id_;self.selected[id_]=self.samples[id_][-1][0]
        return sorted((visible[id_] for id_ in self.selected if id_ in visible),key=lambda t:t.id)
