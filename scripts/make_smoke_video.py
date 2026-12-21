"""Create a 5-second synthetic background; does not use student footage."""
from pathlib import Path
import cv2
import numpy as np
path=Path("data/synthetic_smoke.mp4")
path.parent.mkdir(exist_ok=True)
writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),30,(1280,720))
assert writer.isOpened()
for n in range(150):
    frame=np.full((720,1280,3),(32,43,49),dtype=np.uint8)
    cv2.putText(frame,"JRMicroVision / synthetic input",(50,350),cv2.FONT_HERSHEY_SIMPLEX,1.1,(90,100,120),2)
    writer.write(frame)
writer.release()
print(path)
