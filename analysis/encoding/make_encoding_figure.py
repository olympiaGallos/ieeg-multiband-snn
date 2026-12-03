#!/usr/bin/env python3
"""Encoding trade-off figure and summary table.
Reads shipped CSVs only:
  data/source_data/encoding/encoding_tradeoff_causal.csv  (per-seizure CR, sparsity, spike rate)
  data/source_data/main_results/f1_per_patient.csv        (per-patient F1 by encoding)
Reproduces the corrected wideband values (median CR 12.3x, IQR 9.7-21.4, 91.9% sparsity)
and writes a 4-panel figure plus a per-mode summary table."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
ENC = pd.read_csv(ROOT/"data/source_data/encoding/encoding_tradeoff_causal.csv")
F1  = pd.read_csv(ROOT/"data/source_data/main_results/f1_per_patient.csv")
OUT = ROOT/"results/encoding"; OUT.mkdir(parents=True, exist_ok=True)
order=["Bio","Fixed","Wideband"]; pal={"Bio":"#1f77b4","Fixed":"#ff7f0e","Wideband":"#2ca02c"}
mk={"Bio":"o","Fixed":"s","Wideband":"^"}; lab={"Bio":"Bio τ","Fixed":"Fixed τ","Wideband":"Wideband"}

# ---- summary table ----
rows=[]
for m in order:
    s=ENC[ENC["mode"]==m]
    rows.append(dict(mode=m, CR_median=s.compression_ratio.median(),
                     CR_IQR_lo=s.compression_ratio.quantile(.25), CR_IQR_hi=s.compression_ratio.quantile(.75),
                     sparsity_median_pct=100*s.global_sparsity.median(),
                     spikes_per_sample_median=s.spikes_per_input_sample.median()))
tab=pd.DataFrame(rows); tab.to_csv(OUT/"encoding_metrics_summary.csv", index=False)
print(tab.to_string(index=False))

# per-patient aggregation for the scatter panels
enc_pp=ENC.groupby(["patient","mode"]).agg(CR=("compression_ratio","median"),
        S=("global_sparsity","median"), eta=("spikes_per_input_sample","mean"),
        nch=("num_channels","first")).reset_index()
f1_pp=F1.rename(columns={"patient":"pid"})[["pid","mode","f1"]].rename(columns={"pid":"patient"})
d=enc_pp.merge(f1_pp, on=["patient","mode"], how="inner")

fig,axs=plt.subplots(2,2,figsize=(13,10.5)); fig.subplots_adjust(hspace=0.28,wspace=0.24)
(axA,axC),(axB,axD)=axs
def box(ax,col,ylabel,title,fmt="{:.3f}"):
    data=[d[d["mode"]==m][col].values for m in order]
    bp=ax.boxplot(data,patch_artist=True,tick_labels=[lab[m] for m in order],widths=0.6,
        medianprops=dict(linewidth=0))
    for p,m in zip(bp["boxes"],order): p.set_facecolor(pal[m]); p.set_alpha(0.68)
    for i,m in enumerate(order):
        v=d[d["mode"]==m][col].values
        ax.scatter(np.random.default_rng(i).normal(i+1,0.05,len(v)),v,s=26,color="k",alpha=0.8,zorder=3)
        mu=float(np.mean(v)); ax.plot([i+0.62,i+1.38],[mu,mu],color="red",lw=2,zorder=4)
        ax.text(i+1,mu,fmt.format(mu),ha="center",va="center",fontsize=10,fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25",fc="white",ec="gray",alpha=0.9))
    ax.set_ylabel(ylabel,fontweight="bold"); ax.set_xlabel("Encoding",fontweight="bold")
    ax.set_title(title,loc="left",fontweight="bold"); ax.grid(True,axis="y",alpha=0.3)
box(axA,"f1","F1-score","A.  F1 by encoding"); axA.set_ylim(0.3,1.0)
for m in order:
    s=d[d["mode"]==m]; axB.scatter(s["nch"],s["f1"],c=pal[m],marker=mk[m],s=85,edgecolors="k",lw=1.1,alpha=0.85,label=lab[m])
axB.set_xlabel("Number of EEG channels",fontweight="bold"); axB.set_ylabel("F1-score",fontweight="bold")
axB.set_title("B.  F1 vs channel count",loc="left",fontweight="bold"); axB.grid(True,alpha=0.3); axB.legend(); axB.set_ylim(0.3,1.0)
for m in order:
    s=d[d["mode"]==m]; axC.scatter(s["S"],s["CR"],c=pal[m],marker=mk[m],s=85,edgecolors="k",lw=1.1,alpha=0.85,label=lab[m])
axC.set_yscale("log"); axC.set_xlabel("Global sparsity",fontweight="bold"); axC.set_ylabel("Compression ratio",fontweight="bold")
axC.set_title("C.  Sparsity–compression",loc="left",fontweight="bold"); axC.grid(True,which="both",alpha=0.3); axC.legend()
box(axD,"eta","Spike density (spikes/sample/channel)","D.  Spike density",fmt="{:.4f}")
fig.savefig(OUT/"encoding_figure.png",dpi=200,bbox_inches="tight"); fig.savefig(OUT/"encoding_figure.pdf",bbox_inches="tight")
print(f"\nsaved {OUT/'encoding_figure.png'}")
if __name__=="__main__": pass
