"""Polish-language versions of the figures used in the article (rendered at 450 dpi)."""
import sys; sys.argv=['x']
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
d=pd.read_csv(mf.RES/"e1_test.csv")
if "error" in d: d=d[d["error"].isna()]
full=d.groupby(["method","dataset"]).ARI.mean().unstack().dropna()
ranks=full.rank(ascending=False,axis=0).mean(axis=1).sort_values()
fr=stats.friedmanchisquare(*[full.loc[m].values for m in full.index]); k,n=full.shape
q={16:3.426}; cd=q[k]*np.sqrt(k*(k+1)/(6*n))
PL={"Spectral":"Klasteryzacja spektralna","MiniBatchKMeans":"Mini-Batch K-Means","K-Means+filter":"K-Means + filtr","GMM+filter":"GMM + filtr","rho-DBSCAN":"ρ-approximate DBSCAN"}
fig,ax=plt.subplots(figsize=(5.2,3.4)); ys=np.arange(len(ranks))
ax.barh(ys,ranks.values,color=[mf.C.get(m,"#8a8985") for m in ranks.index],height=0.6)
ax.set_yticks(ys,[PL.get(m,m) for m in ranks.index]); ax.invert_yaxis()
ax.set_xlabel("Średnia ranga według ARI na siedmiu zbiorach (niższa = lepsza)")
ax.grid(axis="y",visible=False)
for y_,v in zip(ys,ranks.values): ax.text(v+0.08,y_,f"{v:.2f}".replace(".",","),va="center",color="#52514e",fontsize=8)
ax.set_title(f"Test Friedmana: p = {fr.pvalue:.3g}; Nemenyi CD = {cd:.2f}".replace(".",","),fontsize=9,color="#52514e")
fig.tight_layout(); fig.savefig(str(mf.FIG / "e1_average_ranks.png"),dpi=450,bbox_inches="tight"); print(fr.pvalue,cd)
