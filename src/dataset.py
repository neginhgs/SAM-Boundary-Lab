import json
from pathlib import Path
import numpy as np
from PIL import Image
from .config import ROOT
from .geometry import clip_box, expand_box

ANNOTATIONS = ROOT / "data/annotations/instances_val2017.json"
MANIFEST = ROOT / "data/splits.json"
IMAGES = ROOT / "data/val2017"

def build_manifest(cfg, annotation_path=ANNOTATIONS):
    from pycocotools.coco import COCO
    coco = COCO(str(annotation_path))
    rng = np.random.default_rng(cfg["seed"])
    eligible = {}
    for image_id in sorted(coco.imgs):
        img = coco.imgs[image_id]
        ids = sorted(a["id"] for a in coco.imgToAnns[image_id]
                     if not a.get("iscrowd") and a.get("area",0) >= cfg["min_mask_area"]
                     and a["bbox"][2]>=2 and a["bbox"][3]>=2 and a.get("segmentation"))
        if ids:
            eligible[image_id] = ids
    count = cfg["validation_images"] + cfg["test_images"]
    if len(eligible) < count:
        raise ValueError("Not enough eligible images")
    chosen = rng.permutation(sorted(eligible))[:count]
    splits = {}
    for name, ids in (("validation",chosen[:cfg["validation_images"]]),("test",chosen[cfg["validation_images"]:])):
        rows = []
        for image_id in map(int,ids):
            ids_ann = rng.permutation(eligible[image_id])[:cfg["max_instances_per_image"]]
            rows.append({"image_id":image_id,"file_name":coco.imgs[image_id]["file_name"],
                         "annotation_ids":list(map(int,ids_ann))})
        splits[name] = rows
    return {"seed":cfg["seed"],"splits":splits,"sampling":{k:cfg[k] for k in
            ("validation_images","test_images","max_instances_per_image","min_mask_area")}}

def write_manifest(cfg):
    manifest = build_manifest(cfg)
    MANIFEST.parent.mkdir(parents=True,exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest,indent=2))
    return manifest

def load_manifest(cfg):
    if not MANIFEST.exists():
        raise FileNotFoundError("Run python -m scripts.download_dataset first")
    m = json.loads(MANIFEST.read_text())
    if m["seed"] != cfg["seed"] or any(m["sampling"][k]!=cfg[k] for k in m["sampling"]):
        raise ValueError("Manifest configuration mismatch; regenerate explicitly")
    return m

def iter_instances(cfg, split, limit=None):
    from pycocotools.coco import COCO
    coco = COCO(str(ANNOTATIONS))
    rows = load_manifest(cfg)["splits"][split]
    for row in rows[:limit]:
        path = IMAGES / row["file_name"]
        with Image.open(path) as im:
            image = np.array(im.convert("RGB"))
        h,w = image.shape[:2]
        for ann in coco.loadAnns(row["annotation_ids"]):
            gt = coco.annToMask(ann).astype(bool)
            if not gt.any():
                raise ValueError(f"Empty annotation {ann['id']}")
            x,y,bw,bh = ann["bbox"]
            box = expand_box(clip_box((x,y,x+bw,y+bh),w,h),cfg["base_box_padding"],w,h)
            # Max box IoU with other annotated instances, a crowding proxy.
            overlaps=[]
            for other in coco.imgToAnns[row["image_id"]]:
                if other["id"]==ann["id"] or other.get("iscrowd"): continue
                ox,oy,ow,oh=other["bbox"]
                inter=max(0,min(x+bw,ox+ow)-max(x,ox))*max(0,min(y+bh,oy+oh)-max(y,oy))
                union=bw*bh+ow*oh-inter
                overlaps.append(inter/union if union else 0)
            yield dict(crowding=max(overlaps,default=0.0),image_id=row["image_id"],annotation_id=ann["id"],image=image,gt=gt,box=box,
                       category=coco.cats[ann["category_id"]]["name"],file_name=row["file_name"])
