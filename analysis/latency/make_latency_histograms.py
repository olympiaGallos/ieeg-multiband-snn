#!/usr/bin/env python3
"""Detection-latency histograms (Fig. 5F), SNN encodings.
Reads data/source_data/latency/latency_rescored.csv and writes the reported vs
real-time (+3 s window-fill) histograms plus a per-mode summary."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
df=pd.read_csv(ROOT/"data/source_data/latency/latency_rescored.csv")
OUT=ROOT/"results/latency"; OUT.mkdir(parents=True, exist_ok=True)
order=["bio","fixed","wideband"]; pal={"bio":"#1f77b4","fixed":"#ff7f0e","wideband":"#2ca02c"}
lab={"bio":"Multiband (bio-τ)","fixed":"Multiband (fixed-τ)","wideband":"Wideband"}
bins=np.arange(0,22.5,0.5)
fig,(axL,axR)=plt.subplots(1,2,figsize=(12,4.8)); fig.subplots_adjust(wspace=0.22,top=0.82)
def panel(ax,col,title,vline):
    for m in order:
        v=df[df["mode"]==m][col].dropna().values
        ax.hist(v,bins=bins,histtype="step",lw=2,color=pal[m],label=lab[m])
    ax.set_xlabel("Detection latency (s)",fontweight="bold"); ax.set_ylabel("Count (folds)",fontweight="bold")
    ax.set_title(title,loc="left",fontweight="bold"); ax.grid(True,alpha=0.3); ax.set_xlim(-0.5,22)
    ax.axvline(vline,color="red",ls=":",lw=1.5)
panel(axL,"delay_reported_s","A.  Reported (from window start)",0.0); axL.legend()
panel(axR,"delay_realtime_s","B.  Real-time (+3 s window fill)",3.0)
fig.suptitle("Seizure-onset detection latency across patients and LOSO folds (SNN)",y=1.02,fontweight="bold")
fig.savefig(OUT/"latency_histograms.png",dpi=200,bbox_inches="tight"); fig.savefig(OUT/"latency_histograms.pdf",bbox_inches="tight")
rows=[]
for m in order:
    v=df[df["mode"]==m]; rp=v["delay_reported_s"].dropna(); rt=v["delay_realtime_s"].dropna()
    rows.append(dict(mode=m, n_detected=len(rp), reported_median=rp.median(), reported_mean=rp.mean(),
                     frac_le_0_1_pct=100*(rp<=0.1).mean(), realtime_median=rt.median(), realtime_mean=rt.mean()))
pd.DataFrame(rows).to_csv(OUT/"latency_summary.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False)); print(f"\nsaved {OUT/'latency_histograms.png'}")
