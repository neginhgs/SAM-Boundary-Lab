"""Reproducible post-hoc paired, image-cluster bootstrap of saved full results."""
import csv,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"/"analysis"
METRICS=("iou","dice","boundary_f")
SEED=42
REPS=10000

def read(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def index(rows,key):
    result={}
    for r in rows:
        k=(r["image_id"],r["annotation_id"])
        assert k not in result, f"Duplicate: {key}, {k}"
        result[k]=r
    return result

def compare(label, left,right,exclude=set()):
    assert set(left)==set(right),label
    keys=sorted(k for k in left if k[0] not in exclude)
    images=sorted(set(k[0] for k in keys))
    mapping={x:i for i,x in enumerate(images)}
    idx=np.array([mapping[k[0]] for k in keys])
    counts=np.bincount(idx,minlength=len(images))
    rng=np.random.default_rng(SEED)
    sample=rng.integers(0,len(images),size=(REPS,len(images)))
    denom=counts[sample].sum(1)
    results=[]
    for metric in METRICS:
        diff=np.array([float(right[k][metric])-float(left[k][metric]) for k in keys])
        sums=np.bincount(idx,weights=diff,minlength=len(images))
        estimates=sums[sample].sum(1)/denom
        lo,hi=np.quantile(estimates,[.025,.975])
        results.append(dict(comparison=label,subset="exclude_demo" if exclude else "all_test",
            metric=metric,n_images=len(images),n_instances=len(keys),delta_pp=100*diff.mean(),
            ci_low_pp=100*lo,ci_high_pp=100*hi,better=int((diff>1e-12).sum()),
            equal=int((abs(diff)<=1e-12).sum()),worse=int((diff< -1e-12).sum())))
    return results

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    test=read(ROOT/"results/main/per_instance.csv")
    val=read(ROOT/"results/validation/per_instance.csv")
    ab=read(ROOT/"results/ablations/per_instance.csv")
    manifest=json.loads((ROOT/"results/main/split_manifest.json").read_text())
    expected={name:{(str(r["image_id"]),str(a)) for r in rows for a in r["annotation_ids"]} for name,rows in manifest["splits"].items()}
    assert not {x[0] for x in expected["test"]}&{x[0] for x in expected["validation"]}
    methods={m:index([r for r in test if r["method"]==m],m) for m in ("grabcut","sam","crop_sam")}
    for m in methods:
        assert set(methods[m])==expected["test"]
        assert set(index([r for r in val if r["method"]==m],m))==expected["validation"]
    conditions={(s,c):index([r for r in ab if r["study"]==s and r["condition"]==c],(s,c))
           for s,c in sorted({(r["study"],r["condition"]) for r in ab})}
    assert len(conditions)==10 and all(set(x)==expected["test"] for x in conditions.values())
    for k,m in [(("box_noise","0.0"),"sam"),(("multimask","False"),"sam"),(("crop_padding","0.25"),"crop_sam")]:
        assert all(abs(float(conditions[k][i][v])-float(methods[m][i][v]))<1e-12 for i in expected["test"] for v in METRICS)
    demo={str(r["image_id"]) for r in manifest["splits"]["test"][:10]}
    comparisons=[("SAM - GrabCut",methods["grabcut"],methods["sam"]),
         ("Crop-SAM - SAM",methods["sam"],methods["crop_sam"]),
         ("SAM multi - single",conditions["multimask","False"],conditions["multimask","True"]),
         ("20% noise - 0%",conditions["box_noise","0.0"],conditions["box_noise","0.2"]),
         ("100% crop - 25% crop",conditions["crop_padding","0.25"],conditions["crop_padding","1.0"])]
    result=[]
    for label,l,r in comparisons:
        result.extend(compare(label,l,r))
        result.extend(compare(label,l,r,demo))
    write(OUT/"paired_bootstrap.csv",result)
    summary=[]
    for name,rs in methods.items():
        for label,excluded in [("all_test",set()),("exclude_demo",demo)]:
            selected=[r for k,r in rs.items() if k[0] not in excluded]
            summary.append(dict(method=name,subset=label,n=len(selected),**{m:np.mean([float(r[m]) for r in selected]) for m in METRICS}))
    write(OUT/"sensitivity.csv",summary)
    print("Validated both splits, all three method pairs, and all 10 ablation configurations.")
    print("Bootstrap:",OUT/"paired_bootstrap.csv")
if __name__=="__main__":main()
