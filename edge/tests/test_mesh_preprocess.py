"""Verify geometry and the resize-before-convert call order; OpenCV tests on Pi."""
import unittest
import importlib.util
import numpy as np
from mesh import i420_allocate,i420_planes,resize_i420_crop,preprocess_crop,aligned_roi_side,stage_factor,square_roi


class SpyCV:
    INTER_AREA=1
    INTER_LINEAR=2
    BORDER_CONSTANT=0
    COLOR_YUV2RGB_I420=100

    def __init__(self):
        self.calls=[]

    def copyMakeBorder(self,image,top,bottom,left,right,border,value):
        self.calls.append(("pad",image.shape,(top,bottom,left,right),value))
        return np.pad(image,((top,bottom),(left,right)),constant_values=value)

    def resize(self,image,dsize,dst=None,interpolation=None):
        self.calls.append(("resize",image.shape,dsize,interpolation))
        w,h=dsize
        iy=np.floor(np.arange(h)*image.shape[0]/h).astype(int)
        ix=np.floor(np.arange(w)*image.shape[1]/w).astype(int)
        small=image[np.ix_(iy,ix)]
        if dst is not None:
            np.copyto(dst,small); return dst
        return small

    def cvtColor(self,image,code):
        self.calls.append(("convert",image.shape,code))
        # Spy, not an implementation of YUV conversion.
        return np.zeros((192,192,3),np.uint8)


class TestYuvPath(unittest.TestCase):
    def test_packed_planes_and_conversion_order(self):
        packed,planes=i420_allocate(768,768)
        for p,v in zip(planes,(90,100,160)): p.fill(v)
        cv=SpyCV()
        result=preprocess_crop(cv,(packed,(0,0,0,0)))
        self.assertEqual(result.shape,(192,192,3))
        self.assertEqual(cv.calls,[
            ("resize",(768,768),(192,192),SpyCV.INTER_AREA),
            ("resize",(384,384),(96,96),SpyCV.INTER_AREA),
            ("resize",(384,384),(96,96),SpyCV.INTER_AREA),
            ("convert",(288,192),SpyCV.COLOR_YUV2RGB_I420)])

    def test_planes_padded_before_resize(self):
        packed,planes=i420_allocate(192,384)
        for p,v in zip(planes,(44,90,162)): p.fill(v)
        cv=SpyCV()
        out=resize_i420_crop(cv,(packed,(96,0,96,0)))
        y,u,v=i420_planes(out,192,192)
        np.testing.assert_array_equal(y[:,0:48],114)
        np.testing.assert_array_equal(y[:,48:144],44)
        np.testing.assert_array_equal(y[:,144:],114)
        np.testing.assert_array_equal(u[:,:24],128)
        np.testing.assert_array_equal(u[:,24:72],90)
        np.testing.assert_array_equal(v[:,24:72],162)
        self.assertEqual(cv.calls[0],("pad",(384,192),(0,0,96,96),114))
        self.assertEqual(cv.calls[2],("pad",(192,96),(0,0,48,48),128))

    def test_invalid_padding_rejected(self):
        crop,_=i420_allocate(192,192)
        cv=SpyCV()
        for pads in ((1,0,0,0),(-2,0,2,0),(2,0,0,0)):
            with self.assertRaises(ValueError): resize_i420_crop(cv,(crop,pads))

    def test_staged_integer_then_small_area(self):
        packed,planes=i420_allocate(1440,1440)
        for p,v in zip(planes,(90,100,160)): p.fill(v)
        cv=SpyCV()
        detail={}
        result=preprocess_crop(cv,(packed,(0,0,0,0)),"staged",detail)
        self.assertEqual(result.shape,(192,192,3))
        self.assertEqual(cv.calls[:2],[
            ("resize",(1440,1440),(480,480),SpyCV.INTER_AREA),
            ("resize",(480,480),(192,192),SpyCV.INTER_AREA)])
        self.assertEqual(cv.calls[2:4],[
            ("resize",(720,720),(240,240),SpyCV.INTER_AREA),
            ("resize",(240,240),(96,96),SpyCV.INTER_AREA)])
        self.assertIn("mesh_resize_stage1",detail)
        self.assertIn("mesh_resize_final",detail)
        self.assertIn("mesh_color",detail)

    def test_padding_after_integer_stage_when_aligned(self):
        packed,planes=i420_allocate(960,1440)
        for p,v in zip(planes,(44,90,162)): p.fill(v)
        cv=SpyCV()
        out=resize_i420_crop(cv,(packed,(240,0,240,0)),staged=True)
        self.assertEqual(cv.calls[:3],[
            ("resize",(1440,960),(320,480),SpyCV.INTER_AREA),
            ("pad",(480,320),(0,0,80,80),114),
            ("resize",(480,480),(192,192),SpyCV.INTER_AREA)])
        y,u,v=i420_planes(out,192,192)
        np.testing.assert_array_equal(y[:,:32],114)
        np.testing.assert_array_equal(y[:,32:160],44)
        np.testing.assert_array_equal(y[:,160:],114)
        np.testing.assert_array_equal(u[:,:16],128)
        np.testing.assert_array_equal(v[:,16:80],162)

    def test_unaligned_padding_before_stage(self):
        packed,planes=i420_allocate(958,1440)
        for p,v in zip(planes,(44,90,162)): p.fill(v)
        cv=SpyCV()
        out=resize_i420_crop(cv,(packed,(240,0,242,0)),staged=True)
        self.assertEqual(out.shape,(288,192))
        self.assertEqual(cv.calls[0],("pad",(1440,958),(0,0,240,242),114))
        self.assertEqual(cv.calls[1],("resize",(1440,1440),(480,480),SpyCV.INTER_AREA))

    def test_staged_alignment_preserves_cover_and_exact_divisor(self):
        self.assertEqual(aligned_roi_side(1474),1476)
        self.assertEqual(stage_factor(1476),3)
        self.assertEqual(stage_factor(1920),1) # already integer-area
        self.assertEqual(aligned_roi_side(96),96)
        box=[.05,.1,.51,.55]
        old=square_roi(box,3840,2160,1.35)
        new=square_roi(box,3840,2160,1.35,align=True)
        self.assertGreaterEqual(new[2],old[2])
        self.assertLessEqual(new[0],old[0]);self.assertLessEqual(new[1],old[1])
        self.assertGreaterEqual(new[0]+new[2],old[0]+old[2])
        self.assertGreaterEqual(new[1]+new[2],old[1]+old[2])

    def test_small_face_uses_linear(self):
        packed,planes=i420_allocate(96,96)
        for p,v in zip(planes,(80,110,150)): p.fill(v)
        cv=SpyCV()
        small=resize_i420_crop(cv,(packed,(0,0,0,0)))
        self.assertEqual(small.shape,(288,192))
        self.assertTrue(all(c[-1]==SpyCV.INTER_LINEAR for c in cv.calls))


@unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV not installed in dev environment")
class TestRealOpenCV(unittest.TestCase):
    def test_uniform_color_matches_legacy(self):
        import cv2
        packed,planes=i420_allocate(768,768)
        for p,v in zip(planes,(110,105,149)): p.fill(v)
        old=preprocess_crop(cv2,(packed,(0,0,0,0)),"rgb")
        new=preprocess_crop(cv2,(packed,(0,0,0,0)),"yuv")
        self.assertEqual(new.shape,old.shape)
        self.assertLessEqual(np.abs(old.astype(int)-new.astype(int)).max(),1)

    def test_staged_uniform_color_matches_direct_yuv(self):
        import cv2
        packed,planes=i420_allocate(1440,1440)
        for p,v in zip(planes,(110,105,149)): p.fill(v)
        a=preprocess_crop(cv2,(packed,(0,0,0,0)),"yuv")
        b=preprocess_crop(cv2,(packed,(0,0,0,0)),"staged")
        self.assertEqual(a.shape,b.shape)
        self.assertLessEqual(np.abs(a.astype(int)-b.astype(int)).max(),1)

    def test_clipped_roi_padding_matches_legacy(self):
        import cv2
        packed,planes=i420_allocate(192,384)
        for p,v in zip(planes,(80,128,128)): p.fill(v)
        a=preprocess_crop(cv2,(packed,(96,0,96,0)),"rgb")
        b=preprocess_crop(cv2,(packed,(96,0,96,0)),"yuv")
        self.assertEqual(b.shape,(192,192,3))
        self.assertLessEqual(np.abs(a.astype(int)-b.astype(int)).max(),2)


if __name__=="__main__": unittest.main()
