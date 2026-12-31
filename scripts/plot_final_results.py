"""Generate presentation-readable figures from measured CSVs only."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"figures"/"analysis"
OUT.mkdir(parents=True,exist_ok=True)
def read(p):
    with (ROOT/p).open() as f:return list(csv.DictReader(f))
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.alpha":.18,"axes.axisbelow":True})
metrics=[("iou","IoU","#1864ab"),("dice","Dice","#229c97"),("boundary_f","Boundary F-score","#c36b2b")]
r=read("results/main/summary.csv")
fig,ax=plt.subplots(figsize=(9,4.7))
x=np.arange(3)
for j,(key,label,color) in enumerate(metrics):
    bars=ax.bar(x+(j-1)*.24,[100*float(z[key]) for z in r],.23,label=label,color=color)
    ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
ax.set_xticks(x,["GrabCut","SAM ViT-B","Crop-SAM (25%)"]);ax.set_ylim(0,100);ax.set_ylabel("Mean per-instance score (%)")
ax.legend(loc="upper left",ncol=3,frameon=False,bbox_to_anchor=(0,1.10));fig.suptitle("Full test comparison — 1,020 objects, 400 images",fontweight="bold")
fig.tight_layout();fig.savefig(OUT/"main_comparison.png",dpi=180,bbox_inches="tight");plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(13,4.6),sharey=True)
for ax,(name,title,labels) in zip(axes,[("box_noise","Prompt noise",["0%","5%","10%","20%"]),("crop_padding","Crop context",["10%","25%","50%","100%"]),("multimask","Candidate selection",["Single","Multiple"])]):
    rs=read(f"results/ablations/{name}.csv")
    for key,label,color in metrics:
        ax.plot(np.arange(len(rs)),[100*float(z[key]) for z in rs],label=label,color=color,marker="o",linewidth=2)
    ax.set_xticks(np.arange(len(rs)),labels);ax.set_title(title);ax.set_ylim(55,90)
axes[0].set_ylabel("Mean per-instance score (%)")
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(.5,.96))
fig.suptitle("One-factor-at-a-time ablations — same 1,020 objects",fontweight="bold",y=1.02)
fig.tight_layout(rect=(0,0,1,.87));fig.savefig(OUT/"ablation_comparison.png",dpi=180,bbox_inches="tight");plt.close(fig)
print("Figures:",OUT)
