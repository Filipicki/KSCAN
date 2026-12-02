"""Polish-language versions of the figures used in the article (rendered at 450 dpi)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf, pandas as pd, numpy as np, matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
comma=FuncFormatter(lambda v,p: (f"{v:g}").replace(".",","))
d=pd.read_csv(mf.RES/"e5_sensitivity.csv"); e=d[d.param=="eps_mult"]
dss=["iris1M","blobs1M","pendigits","letter","shuttle","mnist","covtype"]
NM={"iris1M":"iris1M","blobs1M":"blobs1M","pendigits":"Pendigits","letter":"Letter","shuttle":"Shuttle","mnist":"MNIST","covtype":"Covertype"}
OUT=str(mf.FIG) + "/"
fig,axes=plt.subplots(2,4,figsize=(8.4,4.4),sharex=True)
for ax,ds in zip(axes.flat,dss):
    for mt in ["K-SCAN","DBSCAN"]:
        s=e[(e.dataset==ds)&(e.method==mt)].groupby("value")["ARI"].mean()
        mf.line(ax,s.index,s.values,mt,lw=1.6,ms=4)
    ax.axvline(1.0,color="#8a8985",lw=0.8,ls=":"); ax.set_title(NM[ds],fontsize=9)
    ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
last=axes.flat[7]; h,l_=axes.flat[0].get_legend_handles_labels(); last.axis("off")
last.legend(h,l_,loc="center",fontsize=9)
for ax in axes[1,:3]: ax.set_xlabel("ε względem wartości z E1")
axes[0,3].set_xlabel("ε względem wartości z E1"); axes[0,3].xaxis.set_tick_params(labelbottom=True)
for ax in axes[:,0]: ax.set_ylabel("ARI")
fig.tight_layout(); fig.savefig(OUT+"e5_eps_sensitivity.png",dpi=450,bbox_inches="tight"); plt.close(fig)
COL=dict(zip(dss,["#52514e","#2a78d6","#eb6834","#eda100","#1baf7a","#e87ba4","#008300"]))
fig,axes=plt.subplots(1,2,figsize=(7.4,2.9))
for ds in dss:
    for i,par in enumerate(["mass_mult","k_micro"]):
        s=d[(d.param==par)&(d.dataset==ds)].groupby("value")["ARI"].mean()
        axes[i].plot(s.index,s.values,marker="o",lw=1.4,ms=4,label=NM[ds],color=COL[ds])
for ax in axes:
    ax.set_xscale("log"); ax.set_ylabel("ARI"); ax.yaxis.set_major_formatter(comma); ax.xaxis.set_major_formatter(comma)
axes[0].set_xlabel("MinPts / średnia masa mikro-klastra"); axes[1].set_xlabel("Liczba mikro-klastrów k′")
axes[1].legend(fontsize=7,loc="center left",bbox_to_anchor=(1.0,0.5))
fig.tight_layout(); fig.savefig(OUT+"e5_minpts_kprime.png",dpi=450,bbox_inches="tight")
print(d[d.param=="k_micro"].groupby("dataset").value.unique().to_dict())
