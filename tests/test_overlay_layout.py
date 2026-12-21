"""Render synthetic pixels only; preserve missing slots and bounded HUD layout."""
import sys,unittest
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from microvision.overlay import draw_hud,layout,tag_position,signed_bar,composite_regions
from microvision.individual import IndividualHistory
from microvision.person_first import synthetic_people,PersonBoxTracker,PersonPoseAssembler,synthetic_selected_poses
from microvision.face import synthetic_faces
from microvision.facial_activity import FacialActivity
from microvision.facial_geometry import FacialGeometry
from microvision.continuity import VisualContinuity

class OverlayLayoutTest(unittest.TestCase):
    def test_dock_fits_landscape_and_portrait(self):
        for w,h in [(1280,720),(1920,1080),(640,360),(720,1280),(1080,1920)]:
            for n in (1,2,4):
                for face,activity,geometry in ((False,False,False),(True,False,False),(True,True,True)):
                    sc,pad,gap,header,card,y,cw,cols=layout(w,h,n,face,activity,geometry)
                    self.assertGreater(y,pad+header+gap)
                    self.assertLessEqual(h-y,.46*h)
                    self.assertGreater(cw,0)
                    self.assertAlmostEqual(pad+cols*cw+(cols-1)*gap,w-pad,places=6)
    def test_scene_tags_avoid_collisions_and_dock(self):
        occupied=[]
        a=tag_position((100,100,210,300),100,20,640,40,240,8,occupied,3)
        b=tag_position((100,100,210,300),100,20,640,40,240,8,occupied,3)
        self.assertIsNotNone(a);self.assertIsNotNone(b)
        self.assertNotEqual(a,b)
        self.assertTrue(a[3]<=b[1] or b[3]<=a[1] or a[2]<=b[0] or b[2]<=a[0])
        self.assertIsNone(tag_position((30,250,100,320),90,20,640,40,240,8,occupied,3))
    def test_signed_bar_missing_and_negative(self):
        im=Image.new("RGBA",(110,20));d=ImageDraw.Draw(im)
        signed_bar(d,5,5,100,6,-5,10,(220,180,40),True)
        self.assertEqual(im.getpixel((40,7)),(220,180,40,255))
        self.assertNotEqual(im.getpixel((70,7)),(220,180,40,255))
        signed_bar(d,5,5,100,6,None,10,(220,180,40),True)
        self.assertNotEqual(im.getpixel((40,7)),(220,180,40,255))
    def test_partial_compositing_matches_full_alpha(self):
        frame=np.full((80,120,3),(18,29,45),np.uint8)
        hud=Image.new("RGBA",(120,80));d=ImageDraw.Draw(hud)
        d.rectangle((4,3,110,20),fill=(22,50,100,160))
        d.rounded_rectangle((12,40,100,70),radius=5,fill=(90,120,180,220))
        expected=np.asarray(Image.alpha_composite(Image.fromarray(frame[:,:,::-1]).convert("RGBA"),hud).convert("RGB"))[:,:,::-1]
        actual=composite_regions(frame.copy(),hud,[(0,0,120,21),(0,40,120,80)])
        np.testing.assert_array_equal(actual,expected)
    def test_draw_all_modes_and_missing_slots(self):
        for w,h in ((1280,720),(720,1280),(640,360)):
            frame=np.full((h,w,3),35,np.uint8)
            people=synthetic_people(frame,0,30,False)
            tracker=PersonBoxTracker();selected=tracker.update([d for d,_ in people],0,30)[:4]
            poses,_=PersonPoseAssembler().assemble(0,30,selected,synthetic_selected_poses(selected,people))
            slots=[x.id for x in selected];faces=synthetic_faces(frame,poses,0,True,True)
            indiv=IndividualHistory(240);indiv.update(0,poses,{},.35)
            activity=FacialActivity(30);activity.update(0,faces,slots)
            geometry=FacialGeometry(30);geometry.update(0,faces,slots)
            visual=VisualContinuity()
            rp,rf=visual.update(0,poses,faces,slots)
            for kwargs in ({},{'face_mode':True,'faces':faces,'render_faces':rf},{'face_mode':True,'faces':faces,'activity':activity,'geometry':geometry}):
                result=draw_hud(frame,poses,indiv,0,30,30,3.,"SMOKE",.35,slot_ids=slots,person_tracks=selected,render_tracks=rp,visual=visual,**kwargs)
                self.assertEqual(result.shape,frame.shape);self.assertEqual(result.dtype,np.uint8)
            result=draw_hud(frame,[],indiv,1,30,30,3.,"SMOKE",.35,slot_ids=slots,person_tracks=[],face_mode=True,activity=activity,geometry=geometry)
            self.assertEqual(result.shape,frame.shape)

if __name__=="__main__":unittest.main()
