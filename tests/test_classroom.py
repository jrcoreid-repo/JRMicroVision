"""Synthetic/geometry tests; no classroom footage or downloads."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from microvision.classroom import (tiles,enhance,FaceBox,merge_faces,pose_observations,
    merge_poses,zone_motion,zone_face_counts,zone_dock_layout,FlowBackend,SceneFaceDetector,render,
    MotionDisplayEMA,smooth_motion_overlay,TilePool,pose_candidates,face_candidates)
from microvision.tracker import Detection

def detection(x,y):
    p=np.column_stack((np.linspace(x,x+30,17),np.linspace(y,y+60,17)))
    return Detection(p,np.ones(17),np.array([x,y,x+30,y+60]),.95)

class ClassModeTests(unittest.TestCase):
    def test_tiles_full_coverage(self):
        for n in (1,2,3):
            rects=list(tiles(129,97,n));self.assertEqual(len(rects),1 if n==1 else 1+n*n)
            mask=np.zeros((97,129),bool)
            for x,y,x2,y2 in rects[1:] if n>1 else rects:mask[y:y2,x:x2]=True
            self.assertTrue(mask.all())
    def test_enhance_preserves_shape_and_input(self):
        frame=np.full((64,80,3),120,np.uint8);before=frame.copy()
        for mode in ("none","contrast","denoise"):self.assertEqual(enhance(frame,mode).shape,frame.shape)
        np.testing.assert_array_equal(frame,before)
    def test_merge_more_than_four_poses(self):
        original=[detection(i*100,20) for i in range(8)]
        merged=merge_poses(original+[detection(i*100+1,20) for i in range(8)],.35)
        self.assertEqual(len(merged),8)
    def test_pose_tile_offset(self):
        class Engine:
            def infer(self,frame):return [detection(4,5)]
        r=pose_observations(Engine(),np.zeros((200,300,3),np.uint8),[(50,60,150,180)],.35)
        np.testing.assert_allclose(r[0].points[0],[54,65])
    def test_face_nms(self):
        r=merge_faces([FaceBox((10,10,60,60),.9),FaceBox((12,12,58,58),.8),FaceBox((70,10,95,40),.7)])
        self.assertEqual(len(r),2)
    def test_face_tile_scale_mapping(self):
        class Mock:
            def setInputSize(self,size):self.size=size
            def detect(self,frame):return 1,np.array([[20,20,40,40,0,0,0,0,0,0,0,0,0,0,.9]])
        d=SceneFaceDetector.__new__(SceneFaceDetector);d.det=Mock();d.min_px=10;d.max_side=1280;d.upscale=2
        result=d.infer(np.zeros((200,200,3),np.uint8),[(50,60,150,160)])
        self.assertEqual(result[0].box,(60,70,80,90))
    def test_motion_missing_and_roi(self):
        g=(2,2);r=(0,0,1,1);shape=(100,100,3)
        self.assertEqual(zone_motion(None,shape,30,g,r,.3),([None]*4,None))
        flow=np.zeros((10,10,2),np.float32);flow[:5,:5,0]=2
        values,mean=zone_motion(flow,shape,30,g,r,.3)
        self.assertEqual(values,[100,0,0,0]);self.assertEqual(mean,25)
        values,mean=zone_motion(flow,shape,30,g,(0,.5,1,1),.3);self.assertEqual(mean,0)
    def test_dis_first_frame_invalid_then_static(self):
        engine=FlowBackend("dis","cpu",480);frame=np.zeros((160,240,3),np.uint8)
        self.assertIsNone(engine.update(frame))
        values,mean=zone_motion(engine.update(frame),frame.shape,30,(4,3),(0,0,1,1),.3)
        self.assertEqual(mean,0)
    def test_local_motion_not_full_scene(self):
        import cv2
        engine=FlowBackend("dis","cpu",480)
        f=np.zeros((240,320,3),np.uint8);g=f.copy()
        cv2.rectangle(f,(35,70),(75,110),(180,180,180),-1)
        cv2.rectangle(g,(40,70),(80,110),(180,180,180),-1)
        engine.update(f);z,mean=zone_motion(engine.update(g),g.shape,30,(4,3),(0,0,1,1),.3)
        self.assertGreater(mean,0);self.assertLess(mean,15)
        self.assertEqual(z[-1],0)
    def test_face_counts_by_zone_and_missing(self):
        boxes=[FaceBox((10,10,30,30),.9),FaceBox((65,65,85,85),.8),FaceBox((70,10,90,30),.9)]
        self.assertEqual(zone_face_counts(boxes,(100,100,3),(2,2),(0,0,1,1)),[1,1,0,1])
        self.assertEqual(zone_face_counts(None,(100,100,3),(2,2),(0,0,1,1)),[None]*4)
        self.assertEqual(zone_face_counts([],(100,100,3),(2,2),(0,0,1,1)),[0]*4)
        self.assertEqual(sum(zone_face_counts(boxes,(100,100,3),(2,2),(0,0,.5,1))),1)
    def test_zone_strip_layout(self):
        l=zone_dock_layout(1280,720,12,1)
        self.assertEqual(l[-3:-1],(12,1));self.assertLess(l[-1],102)
        self.assertEqual(zone_dock_layout(1280,720,12,1,False)[-2],0)
        self.assertEqual(zone_dock_layout(320,180,36,.25)[-2],0)
    def test_display_ema_time_constant(self):
        results=[]
        for fps in (30,120):
            ema=MotionDisplayEMA(fps,.75)
            ema.update([0])
            for _ in range(fps):result=ema.update([20])
            results.append(result[0])
        self.assertAlmostEqual(*results,places=10)
        self.assertGreater(results[0],0)
        self.assertLess(results[0],20)
    def test_display_ema_missing_and_disabled(self):
        ema=MotionDisplayEMA(30,.75)
        self.assertEqual(ema.update([12,5]),[12,5])
        self.assertEqual(ema.update([None,float("nan")]),[None,None])
        self.assertEqual(ema.update([2,0]),[2,0])
        ema=MotionDisplayEMA(30,0)
        ema.update([10]);self.assertEqual(ema.update([0]),[0])
    def test_smooth_overlay_zero_and_missing(self):
        frame=np.full((180,320,3),100,np.uint8)
        for zones in ([None]*4,[0]*4,[0,None,0,None]):
            out=frame.copy();smooth_motion_overlay(out,zones,(2,2),(0,0,1,1),20.)
            np.testing.assert_array_equal(out,frame)
    def test_smooth_overlay_gradient_and_roi(self):
        frame=np.full((180,320,3),100,np.uint8);out=frame.copy()
        smooth_motion_overlay(out,[0,20,0,20],(2,2),(.125,0,.875,1),20.)
        np.testing.assert_array_equal(out[:,:40],frame[:,:40])
        np.testing.assert_array_equal(out[:,280:],frame[:,280:])
        self.assertGreater(len(np.unique(out[90,100:220,:],axis=0)),20)
        self.assertLess(np.abs(out[90,159].astype(int)-out[90,160]).max(),8)
        self.assertTrue(np.array_equal(out[90,45],frame[90,45]))
    def test_smooth_overlay_missing_not_hotspot(self):
        frame=np.full((180,320,3),100,np.uint8);out=frame.copy()
        smooth_motion_overlay(out,[20,None,20,None],(2,2),(0,0,1,1),20.)
        np.testing.assert_array_equal(out[:,200:],frame[:,200:])
        self.assertFalse(np.array_equal(out[:,30:100],frame[:,30:100]))
    def test_heatmap_opacity_and_saturation(self):
        frame=np.full((180,320,3),80,np.uint8)
        weak=frame.copy();strong=frame.copy();off=frame.copy();saturated=frame.copy()
        zones=[3]*4;grid=(2,2);roi=(0,0,1,1)
        smooth_motion_overlay(weak,zones,grid,roi,20.,.4)
        smooth_motion_overlay(strong,zones,grid,roi,20.,.75)
        smooth_motion_overlay(off,zones,grid,roi,20.,0.)
        smooth_motion_overlay(saturated,zones,grid,roi,8.,.75)
        np.testing.assert_array_equal(off,frame)
        delta=lambda a:np.abs(a.astype(float)-frame).mean()
        self.assertGreater(delta(strong),delta(weak))
        self.assertGreater(delta(saturated),delta(strong))
    def test_parallel_tile_candidates_order_and_merge(self):
        import time,threading
        class Engine:
            def __init__(self):self.lock=threading.Lock()
            def infer(self,frame):
                # Deliberately vary completion time and ensure exclusive engine use.
                assert self.lock.acquire(blocking=False)
                try:
                    time.sleep(.002 if frame[0,0,0]%2 else .004)
                    return [detection(4,5)]
                finally:self.lock.release()
        frame=np.zeros((200,300,3),np.uint8)
        regions=list(tiles(300,200,2))
        expected=pose_candidates(Engine(),frame,regions)
        pool=TilePool([Engine(),Engine(),Engine()])
        try:actual=pool.scan(frame,regions,pose_candidates)
        finally:pool.close()
        self.assertEqual(len(actual),len(expected))
        for a,b in zip(actual,expected):
            np.testing.assert_array_equal(a.points,b.points)
            np.testing.assert_array_equal(a.box,b.box)
        self.assertEqual(len(merge_poses(actual,.35)),len(merge_poses(expected,.35)))
    def test_parallel_face_tiles_order_and_merge(self):
        class Mock:
            def setInputSize(self,size):self.size=size
            def detect(self,frame):return 1,np.array([[20,20,40,40,0,0,0,0,0,0,0,0,0,0,.9]])
        def engine():
            d=SceneFaceDetector.__new__(SceneFaceDetector);d.det=Mock();d.min_px=10;d.max_side=1280;d.upscale=2
            return d
        frame=np.zeros((200,300,3),np.uint8);regions=list(tiles(300,200,2))
        expected=engine().infer(frame,regions)
        pool=TilePool([engine(),engine(),engine()])
        try:actual=merge_faces(pool.scan(frame,regions,face_candidates))
        finally:pool.close()
        self.assertEqual(actual,expected)
    def test_hud_shape(self):
        frame=np.zeros((720,1280,3),np.uint8)
        stats=dict(fps="5 / 30",pose="10 ms",face="20 ms",flow="15 ms",gpu="N/A",ram="0.15G")
        out=render(frame,(15,10,4,3.),[3.]*12,(4,3),(0,0,1,1),[None,3.],stats,1,True)
        self.assertEqual(out.shape,frame.shape)
        self.assertFalse(np.all(out==frame))

if __name__=="__main__":unittest.main()
