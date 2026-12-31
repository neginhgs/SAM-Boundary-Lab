import unittest
import numpy as np
from src.metrics import scores,boundary
from src.geometry import clip_box,expand_box,jitter_box,restore_mask
from src.config import load_config
from src.analysis import summarize

class Metrics(unittest.TestCase):
    def test_perfect(self):
        a=np.zeros((20,20),bool);a[4:12,5:14]=1
        self.assertAlmostEqual(scores(a,a)["iou"],1)
        self.assertAlmostEqual(scores(a,a)["boundary_f"],1)
    def test_partial(self):
        a=np.array([[1,1],[0,0]],bool);b=np.array([[1,0],[1,0]],bool)
        s=scores(a,b)
        self.assertAlmostEqual(s["iou"],1/3)
        self.assertAlmostEqual(s["dice"],.5)
        self.assertAlmostEqual(s["precision"],.5)
    def test_disjoint(self):
        a=np.zeros((30,30),bool);a[2:5,2:5]=1
        b=np.zeros_like(a);b[20:23,20:23]=1
        self.assertEqual(scores(a,b)["boundary_f"],0)
        self.assertEqual(scores(a,b)["iou"],0)
    def test_empty(self):
        a=np.zeros((5,5),bool)
        self.assertEqual(scores(a,a)["iou"],1)
        a[1,1]=1
        self.assertEqual(scores(np.zeros_like(a),a)["boundary_f"],0)
    def test_shape(self):
        with self.assertRaises(ValueError):scores(np.zeros((2,2)),np.zeros((2,3)))

class Geometry(unittest.TestCase):
    def test_expansion(self):
        self.assertEqual(expand_box((10,10,20,20),.5,50,50),(5,5,25,25))
    def test_clip(self):
        self.assertEqual(clip_box((-5,-5,50,60),20,30),(0,0,20,30))
    def test_restore(self):
        p=restore_mask(np.ones((3,4),bool),(2,1,6,4),(7,8))
        self.assertEqual(p.sum(),12);self.assertTrue(p[1:4,2:6].all())
    def test_jitter(self):
        b=(10,10,30,30)
        self.assertEqual(jitter_box(b,0,40,40,3),b)
        self.assertEqual(jitter_box(b,.2,40,40,3),jitter_box(b,.2,40,40,3))
    def test_bad_restore(self):
        with self.assertRaises(ValueError):restore_mask(np.ones((2,2)),(0,0,4,4),(5,5))

class Config(unittest.TestCase):
    def test_demo(self):
        c=load_config("configs/demo.yaml")
        self.assertEqual(c["max_eval_images"],10)
        self.assertEqual(c["test_images"],400)
    def test_summary(self):
        self.assertAlmostEqual(summarize([{"method":"sam","iou":.2},{"method":"sam","iou":.8}])[0]["iou"],.5)

if __name__=="__main__":unittest.main()
