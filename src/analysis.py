import csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation,binary_erosion,distance_transform_edt
from .metrics import boundary

METRICS=("iou","dice","boundary_f","precision","recall","pixel_accuracy","seconds","peak_cuda_mib")

def describe(sample):
    g=sample["gt"]
    rgb=sample["image"].astype(float)
    gray=rgb @ np.array([0.299,0.587,0.114])
    inner=g & ~binary_erosion(g,iterations=2)
    outer=binary_dilation(g,iterations=2) & ~g
    contrast=abs(float(gray[inner].mean())-float(gray[outer].mean())) if inner.any() and outer.any() else float("nan")
    area=int(g.sum())
    perimeter=int(boundary(g).sum())
    return dict(relative_area=area/g.size, thickness=float(distance_transform_edt(g)[g].mean()),
                contrast=contrast, irregularity=perimeter**2/max(area,1),crowding=sample["crowding"])

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:
        path.write_text("")
        return
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

def summarize(rows,group="method"):
    groups=defaultdict(list)
    for row in rows: groups[row[group]].append(row)
    result=[]
    for name, items in groups.items():
        out={group:name,"n":len(items)}
        for m in METRICS:
            vals=np.array([float(i[m]) for i in items if i.get(m) not in (None,"")])
            vals=vals[np.isfinite(vals)]
            out[m]=float(vals.mean()) if len(vals) else None
        result.append(out)
    return result

def plot_summary(summary,path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels=[r.get("method",r.get("condition")) for r in summary]
    x=np.arange(len(labels))
    fig,ax=plt.subplots(figsize=(max(7,len(x)*1.3),4))
    for j,key in enumerate(("iou","dice","boundary_f")):
        ax.bar(x+(j-1)*.25,[r[key] for r in summary],width=.25,label=key)
    ax.set_xticks(x,labels,rotation=25,ha="right"); ax.set_ylim(0,1)
    ax.set_ylabel("Mean per-instance score"); ax.legend(); fig.tight_layout()
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=150); plt.close(fig)

def subgroup_summary(rows):
    # Per-instance geometry/appearance flags are derived only for analysis, not as prompts.
    sam=[r for r in rows if r["method"]=="sam"]
    if not sam:return []
    keys=[("small","relative_area",False),("thin","thickness",False),
          ("low_contrast","contrast",False),("complex","irregularity",True),
          ("crowded","crowding",True)]
    output=[]
    for label,key,high in keys:
        finite=[r[key] for r in sam if np.isfinite(r[key])]
        if not finite:continue
        cutoff=float(np.quantile(finite,.75 if high else .25))
        ids={r["annotation_id"] for r in sam if np.isfinite(r[key]) and (r[key]>=cutoff if high else r[key]<=cutoff) and (key!="crowding" or r[key]>0)}
        for r in summarize([r for r in rows if r["annotation_id"] in ids]):
            output.append({"subgroup":label,"threshold":cutoff,**r})
    return output
