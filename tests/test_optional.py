import importlib.util
import json,tempfile,unittest
from pathlib import Path
import numpy as np
from src.config import load_config
from src.dataset import build_manifest
from src.models.grabcut import predict

class Optional(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("cv2"),"OpenCV not installed")
    def test_grabcut_synthetic(self):
        img=np.zeros((80,80,3),np.uint8)
        img[25:55,25:55]=[230,130,80]
        p=predict(img,(20,20,60,60))
        self.assertEqual(p.shape,(80,80))
        self.assertGreater(p[25:55,25:55].mean(),.90)
    @unittest.skipUnless(importlib.util.find_spec("pycocotools"),"pycocotools not installed")
    def test_manifest(self):
        cfg=load_config();cfg.update(validation_images=2,test_images=3,max_instances_per_image=1)
        images=[dict(id=i,file_name=f"{i}.jpg",width=10,height=10) for i in range(1,9)]
        anns=[dict(id=i,image_id=i,category_id=1,area=25,bbox=[1,1,5,5],iscrowd=0,
                   segmentation=[[1,1,6,1,6,6,1,6]]) for i in range(1,9)]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"coco.json";p.write_text(json.dumps(dict(images=images,annotations=anns,categories=[dict(id=1,name="thing")])))
            m=build_manifest(cfg,p);n=build_manifest(cfg,p)
            self.assertEqual(m,n)
            self.assertFalse(set(x["image_id"] for x in m["splits"]["validation"]) & set(x["image_id"] for x in m["splits"]["test"]))
if __name__=="__main__":unittest.main()
