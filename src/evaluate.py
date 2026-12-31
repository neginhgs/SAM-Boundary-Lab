"""Paired prompt-conditioned segmentation evaluation; no fitting on the test set."""
import argparse,json,random,time,platform,sys,shutil
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
import numpy as np
from .config import ROOT,load_config
from .dataset import iter_instances,MANIFEST
from .metrics import scores
from .models import grabcut
from .analysis import describe,write_csv,summarize,plot_summary,subgroup_summary

def run(cfg,split,out,baseline_only=False,limit=None):
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"])
    out.mkdir(parents=True,exist_ok=True)
    sam=None
    if not baseline_only:
        from .models.sam import SAM
        import torch
        torch.manual_seed(cfg["seed"])
        if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg["seed"])
        sam=SAM(cfg)
    rows=[]
    for i,sample in enumerate(iter_instances(cfg,split,limit),1):
        image,gt,box=sample["image"],sample["gt"],sample["box"]
        aid,iid=sample["annotation_id"],sample["image_id"]
        descriptor=describe(sample)
        methods=[("grabcut",lambda:grabcut.predict(image,box,cfg["grabcut_iterations"],cfg["seed"]))]
        if sam:
            methods.extend([("sam",lambda:sam.predict(image,box,iid)),
                            ("crop_sam",lambda:sam.crop_predict(image,box,iid,cfg["crop_padding"]))])
        saved={}
        for name,fn in methods:
            cuda=sam is not None and name!="grabcut" and sam.device=="cuda"
            if sam: sam.image_key=None # cold embedding per object for comparable inference timing
            if cuda:
                sam.torch.cuda.synchronize();sam.torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            # Do not silently drop exceptions or substitute masks.
            pred=fn()
            if cuda:sam.torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            peak=sam.torch.cuda.max_memory_allocated()/2**20 if cuda else None
            rows.append(dict(image_id=iid,annotation_id=aid,category=sample["category"],file_name=sample["file_name"],
                             method=name,**descriptor,**scores(pred,gt,cfg["boundary_tolerance_fraction"]),
                             seconds=elapsed,peak_cuda_mib=peak))
            saved[name]=pred
        predictions=out/"predictions"
        predictions.mkdir(exist_ok=True)
        np.savez_compressed(predictions/f"{aid}.npz",gt=gt,box=box,**saved)
        if i%20==0:print(f"{split}: {i} instances",flush=True)
    if not rows:raise RuntimeError("No instances evaluated")
    write_csv(out/"per_instance.csv",rows)
    summary=summarize(rows)
    write_csv(out/"summary.csv",summary)
    write_csv(out/"subgroups.csv",subgroup_summary(rows))
    plot_summary(summary,out/"metrics.png")
    (out/"run_config.json").write_text(json.dumps(dict(cfg,split=split,max_images=limit,
          baseline_only=baseline_only,model_device=sam.device if sam else "cpu"),indent=2))
    shutil.copyfile(MANIFEST,out/"split_manifest.json")
    packages={}
    for pkg in ("numpy","scipy","opencv-python-headless","pycocotools","torch","torchvision","segment-anything"):
        try:packages[pkg]=version(pkg)
        except PackageNotFoundError:packages[pkg]=None
    hardware={"platform":platform.platform(),"python":sys.version,"packages":packages,
              "gpu":sam.torch.cuda.get_device_name(0) if sam and sam.device=="cuda" else None}
    (out/"environment.json").write_text(json.dumps(hardware,indent=2))
    print(json.dumps(summary,indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/default.yaml")
    p.add_argument("--split",choices=["validation","test"],default="test")
    p.add_argument("--out",default="results/main")
    p.add_argument("--baseline-only",action="store_true")
    args=p.parse_args()
    cfg=load_config(args.config)
    run(cfg,args.split,ROOT/args.out,args.baseline_only,cfg.get("max_eval_images"))
if __name__=="__main__":main()
