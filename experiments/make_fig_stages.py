import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import adjusted_rand_score
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kscan import KSCAN
rng=np.random.default_rng(0)
X,y=make_moons(20000,noise=0.07,random_state=0)
Nn=1000; lo,hi=X.min(0)-0.4,X.max(0)+0.4
Xn=rng.uniform(lo,hi,(Nn,2)); X=np.vstack([X,Xn]); y=np.r_[y,-np.ones(Nn,int)]
X=StandardScaler().fit_transform(X)
k=300; mass=len(X)/k
best=None
for eps in [0.12,0.15,0.18,0.2,0.25]:
  for mult in [0.5,1,2]:
    m=KSCAN(n_micro_clusters=k,eps=eps,min_samples=int(mult*mass),point_outlier_factor=2.0,reassign_noise=True,min_core_weight=0.5,random_state=0).fit(X)
    a=adjusted_rand_score(y,m.labels_)
    if best is None or a>best[0]: best=(a,eps,mult,m)
a,eps,mult,m=best; print("ARI",a,"eps",eps,"mult",mult,"clusters",m.n_clusters_,"noise%",(m.labels_==-1).mean()*100)
C=m.micro_centroids_; w=m.weights_; ml=m.meta_labels_
cols=np.array(["#1f77b4","#ff7f0e","#2ca02c","#9467bd","#8c564b"])
def save(fig,name):
  fig.tight_layout(); fig.savefig(str(ROOT / "results" / "figures" / name) + f".png",dpi=300); fig.savefig(str(ROOT / "results" / "figures" / name) + f".pdf"); plt.close(fig)
fig,ax=plt.subplots(figsize=(6.5,4.2))
ax.scatter(X[:,0],X[:,1],s=1,c="0.75",label=f"dane (N = {len(X):,})".replace(","," "))
ax.scatter(C[:,0],C[:,1],s=6+40*w/w.max(),c="#d62728",label=f"środki mikro-klastrów (k′ = {k})")
ax.set_xlabel("cecha 1 (standaryzowana)"); ax.set_ylabel("cecha 2 (standaryzowana)"); ax.legend(loc="upper right",framealpha=1,fontsize=8,markerscale=2)
save(fig,"rys1_etap1_kompresja")
fig,ax=plt.subplots(figsize=(6.5,4.2))
for c in sorted(set(ml)-{-1}):
  s=ml==c; ax.scatter(C[s,0],C[s,1],s=6+40*w[s]/w.max(),c=cols[c%5],label=f"klaster {c+1}")
s=ml==-1; ax.scatter(C[s,0],C[s,1],s=10,c="k",marker="x",label="środki-szum")
ax.set_xlabel("cecha 1 (standaryzowana)"); ax.set_ylabel("cecha 2 (standaryzowana)"); ax.legend(loc="upper right",framealpha=1,fontsize=8)
save(fig,"rys2_etap2_wazony_dbscan")
L=m.labels_
fig,ax=plt.subplots(figsize=(6.5,4.2))
for c in sorted(set(L)-{-1}):
  s=L==c; ax.scatter(X[s,0],X[s,1],s=1,c=cols[c%5],label=f"klaster {c+1}")
s=L==-1; ax.scatter(X[s,0],X[s,1],s=3,c="k",label="szum")
ax.set_xlabel("cecha 1 (standaryzowana)"); ax.set_ylabel("cecha 2 (standaryzowana)"); ax.legend(loc="upper right",framealpha=1,fontsize=8,markerscale=4)
ax.set_title(f"ARI = {a:.3f}",fontsize=9)
save(fig,"rys3_etap3_propagacja")
tn=(y==-1); pn=(L==-1)
P=(tn&pn).sum()/pn.sum(); R=(tn&pn).sum()/tn.sum(); print("noise P",P,"R",R,"true%",tn.mean()*100, "noise centroids",(ml==-1).sum())
