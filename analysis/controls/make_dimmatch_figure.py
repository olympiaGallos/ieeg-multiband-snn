#!/usr/bin/env python3
"""Dimension/capacity control comparison.
Reads data/source_data/controls/dimmatch_f1_per_patient.csv, recomputes the
5-contrast Holm-adjusted paired Wilcoxon tests, and writes a per-patient F1 bar
figure with the adjusted p-values."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
c=pd.read_csv(ROOT/"data/source_data/controls/dimmatch_f1_per_patient.csv")
OUT=ROOT/"results/controls"; OUT.mkdir(parents=True, exist_ok=True)
def holm(p):
    p=np.asarray(p,float);m=len(p);o=np.argsort(p);a=np.empty(m);run=0
    for r,i in enumerate(o):run=max(run,min(1.,(m-r)*p[i]));a[i]=run
    return a
pairs=[("MB vs WB","MB","WB"),("MB vs WB-dim6","MB","WB_dim6"),("MB vs WB-cap","MB","WB_cap"),
       ("WB-dim6 vs WB","WB_dim6","WB"),("WB-cap vs WB","WB_cap","WB")]
raw=[wilcoxon(c[a],c[b]).pvalue for _,a,b in pairs]; adj=holm(raw)
tab=pd.DataFrame([dict(contrast=n, dF1_pp=100*(c[a].mean()-c[b].mean()), raw_p=r, holm_p=h,
                       n_higher=f"{int((c[a]>c[b]).sum())}/{len(c)}")
                  for (n,a,b),r,h in zip(pairs,raw,adj)])
tab.to_csv(OUT/"dimmatch_paired_tests.csv", index=False); print(tab.to_string(index=False))
cols=["MB","WB","WB_dim6","WB_cap"]; means=[c[k].mean() for k in cols]
fig,ax=plt.subplots(figsize=(7,4.6))
ax.bar(cols,means,color=["#2ca02c","#7f7f7f","#1f77b4","#ff7f0e"],alpha=0.85,edgecolor="k")
for i,k in enumerate(cols):
    ax.scatter(np.random.default_rng(i).normal(i,0.05,len(c)),c[k],s=22,color="k",alpha=0.7,zorder=3)
ax.set_ylabel("Patient-mean F1-score",fontweight="bold")
ax.set_title("Multiband vs dimension/capacity-matched wideband controls",fontweight="bold")
ax.set_ylim(0,1); ax.grid(True,axis="y",alpha=0.3)
fig.savefig(OUT/"dimmatch_figure.png",dpi=200,bbox_inches="tight"); fig.savefig(OUT/"dimmatch_figure.pdf",bbox_inches="tight")
print(f"\nsaved {OUT/'dimmatch_figure.png'}")
