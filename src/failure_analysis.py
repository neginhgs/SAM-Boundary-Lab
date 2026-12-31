"""Seeded selection from different difficulty strata; put observed explanations in report."""
import argparse,csv
import numpy as np
from PIL import Image
from .config import ROOT,load_config
from .dataset import IMAGES

def overlay(image,mask):
    out=image.astype(float).copy()
    out[mask]=.55*out[mask]+.45*np.array([0,225,120])
    return out.astype(np.uint8)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/default.yaml")
    p.add_argument("--input",default="results/main")
    p.add_argument("--out",default="figures/failures")
    args=p.parse_args();cfg=load_config(args.config);inp=ROOT/args.input;out=ROOT/args.out
    out.mkdir(parents=True,exist_ok=True)
    with (inp/"per_instance.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["method"]=="sam"]
    rng=np.random.default_rng(cfg["seed"])
    candidates=[r for r in rows if min(float(r["iou"]),float(r["boundary_f"]))<cfg["failure_iou_threshold"]]
    groups=[("small_object","relative_area",False),("thin_structure_proxy","thickness",False),
            ("low_contrast_proxy","contrast",False),("complex_boundary","irregularity",True),
            ("crowding_proxy","crowding",True)]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    used=set(); notes=["# Failure analysis\n","Selection: SAM IoU or boundary F-score below threshold; seeded random draws from each proxy's quartile. These are proxy categories, not verified causes. Inspect each image and write the observed cause.\n"]
    for typ,key,high in groups:
        vals=[float(r[key]) for r in rows if np.isfinite(float(r[key]))]
        if not vals:continue
        cutoff=np.quantile(vals,.75 if high else .25)
        pool=[r for r in candidates if r["image_id"] not in used and np.isfinite(float(r[key]))
              and (float(r[key])>=cutoff if high else float(r[key])<=cutoff) and (key!="crowding" or float(r[key])>0)]
        if not pool:
            notes.append(f"## {typ}\nNo distinct qualifying failure in this run; expand the evaluation set or inspect additional categories.\n")
            continue
        r=pool[int(rng.integers(len(pool)))];used.add(r["image_id"]);aid=r["annotation_id"]
        with Image.open(IMAGES/r["file_name"]) as im:image=np.array(im.convert("RGB"))
        with np.load(inp/"predictions"/f"{aid}.npz") as z:
            gt=z["gt"];sam=z["sam"]
            error=image.copy();error[sam & ~gt]=[255,65,65];error[~sam & gt]=[30,130,255]
            panels=[("Input",image),("Ground truth",overlay(image,gt))]
            for k in ("grabcut","sam","crop_sam"):
                if k in z:panels.append((k,overlay(image,z[k])))
            panels.append(("SAM error: FP red / FN blue",error))
        fig,axes=plt.subplots(2,3,figsize=(12,8))
        for ax in axes.flat:ax.axis("off")
        for ax,(title,im) in zip(axes.flat,panels):ax.imshow(im);ax.set_title(title)
        fig.suptitle(f"{typ}: {r['category']} | IoU {float(r['iou']):.3f}, BF {float(r['boundary_f']):.3f}")
        fig.tight_layout();name=f"{typ}_{aid}.png";fig.savefig(out/name,dpi=150);plt.close(fig)
        notes.append(f"## {typ}: annotation {aid}\n![Comparison]({name})\n\n"
          f"SAM IoU={r['iou']}, BF={r['boundary_f']}; proxy {key}={r[key]}.\n\n"
          "**Observation:** [Inspect actual mask and error overlay.]\n\n"
          "**Likely cause and proposed fix:** [Write 2–4 sentences based on evidence.]\n")
    (out/"FAILURE_ANALYSIS.md").write_text("\n".join(notes),encoding="utf-8")
    print(f"Selected {len(used)} distinct failure images; manual interpretation still needed.")
if __name__=="__main__":main()
