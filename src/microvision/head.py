"""Observable 2D head geometry, no identity matching or emotional inference."""
import math
import numpy as np

def head_observation(track, threshold=.35, min_eye_distance=8.0):
    """Return image-space head center and approximate eye-line roll (degrees).

    Head center is a visible nose/eye centroid; roll is image-plane only.
    Do not infer gaze, yaw, pitch, emotion or attention from these values.
    """
    points=track.detection.points
    scores=track.detection.scores
    valid=lambda i: i<len(points) and i<len(scores) and scores[i]>=threshold and np.isfinite(points[i]).all()
    core=[i for i in (0,1,2) if valid(i)]
    if not core:
        return None
    center=np.mean(points[core],axis=0)
    roll=None
    if valid(1) and valid(2):
        a,b=points[1],points[2]
        if b[0]<a[0]: a,b=b,a
        dx,dy=b-a
        if math.hypot(float(dx),float(dy))>=min_eye_distance:
            roll=float(math.degrees(math.atan2(dy,dx)))
    return {"x":float(center[0]),"y":float(center[1]),"roll":roll,"visible_points":len(core)}
