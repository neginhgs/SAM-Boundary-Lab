import numpy as np
from ..config import ROOT
from ..geometry import expand_box,restore_mask

class SAM:
    def __init__(self,cfg):
        import torch
        from segment_anything import sam_model_registry,SamPredictor
        self.torch=torch
        self.device=("cuda" if torch.cuda.is_available() else "cpu") if cfg["device"]=="auto" else cfg["device"]
        checkpoint=ROOT/cfg["checkpoint"]
        if not checkpoint.exists():
            raise FileNotFoundError("Run python -m scripts.download_weights")
        model=sam_model_registry[cfg["model_type"]](checkpoint=str(checkpoint))
        model.to(self.device).eval()
        self.predictor=SamPredictor(model)
        self.image_key=None

    def _infer(self,image,box,key,multi):
        with self.torch.inference_mode():
            if self.image_key!=key:
                self.predictor.set_image(image)
                self.image_key=key
            # xyxy uses half-open geometry; last included pixel is x1-1/y1-1.
            x0,y0,x1,y1=box
            masks,quality,_=self.predictor.predict(box=np.array([x0,y0,x1-1,y1-1],dtype=np.float32),
                                                     multimask_output=multi)
        return masks[int(np.argmax(quality))].astype(bool)

    def predict(self,image,box,image_id,multi=False):
        return self._infer(image,box,("full",image_id),multi)

    def crop_predict(self,image,box,image_id,padding=0.25,multi=False):
        h,w=image.shape[:2]
        crop=expand_box(box,padding,w,h)
        x0,y0,x1,y1=crop
        bx0,by0,bx1,by1=box
        local=(bx0-x0,by0-y0,bx1-x0,by1-y0)
        mask=self._infer(np.ascontiguousarray(image[y0:y1,x0:x1]),local,("crop",image_id,crop),multi)
        return restore_mask(mask,crop,(h,w))
