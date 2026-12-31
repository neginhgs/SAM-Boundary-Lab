"""One-factor-at-a-time ablations. Predeclared test grid; no test-based tuning."""
import argparse,random
import numpy as np
from .config import ROOT,load_config
from .dataset import iter_instances
from .geometry import jitter_box
from .metrics import scores
from .models.sam import SAM
from .analysis import write_csv,summarize,plot_summary

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/default.yaml")
    p.add_argument("--split",choices=["validation","test"],default="test")
    p.add_argument("--out",default="results/ablations")
    args=p.parse_args();cfg=load_config(args.config)
    import torch
    random.seed(cfg["seed"]);np.random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"])
    sam=SAM(cfg);out=ROOT/args.out;out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,s in enumerate(iter_instances(cfg,args.split,cfg.get("max_eval_images")),1):
        image,box,gt,iid,aid=s["image"],s["box"],s["gt"],s["image_id"],s["annotation_id"]
        h,w=gt.shape
        def add(study,condition,pred):
            rows.append(dict(study=study,condition=condition,image_id=iid,annotation_id=aid,
                             **scores(pred,gt,cfg["boundary_tolerance_fraction"])))
        # Same jitter direction for each amplitude; prompt varies, all else fixed.
        for noise in cfg["box_noise_levels"]:
            noisy=jitter_box(box,noise,w,h,cfg["seed"]+aid)
            add("box_noise",str(noise),sam.predict(image,noisy,iid))
        for padding in cfg["crop_paddings"]:
            add("crop_padding",str(padding),sam.crop_predict(image,box,iid,padding))
        for multi in (False,True):
            add("multimask",str(multi),sam.predict(image,box,iid,multi))
        if i%20==0:print(f"Ablations: {i} instances",flush=True)
    if not rows:raise RuntimeError("No instances evaluated")
    write_csv(out/"per_instance.csv",rows)
    for study in ("box_noise","crop_padding","multimask"):
        summary=summarize([r for r in rows if r["study"]==study],"condition")
        write_csv(out/f"{study}.csv",summary)
        plot_summary(summary,out/f"{study}.png")
    print("Ablation outputs:",out)
if __name__=="__main__":main()
