"""DPA (dadapy, numpy<2) na DOKLADNIE tych samych czesciach co E1/E3 u Filipa (protokol equal-robust).
DPA jest deterministyczna -> walidacja i test: 1 przebieg na probke."""
import sys, time, glob, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sota_dpa import DPA
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
D = str(ROOT / "dpa_parts") + "/"; P = "stratified-3way-equal-robust"
GRID = [({"Z": z, "halo": h}) for z in (1.0, 1.65, 2.5, 3.5, 5.0) for h in (False, True)]

def m1(y, lab):  # jak metrics() w e1_benchmark
    c = y != -1
    o = dict(ARI=ari(y, lab), ARI_clean=ari(y[c], lab[c]), NMI=nmi(y, lab),
             n_clusters=len(set(lab.tolist()) - {-1}), noise_pct=100 * float(np.mean(lab == -1)))
    if (~c).any():
        t, p = ~c, lab == -1
        tp, fp, fn, tn = np.sum(t & p), np.sum(c & p), np.sum(t & ~p), np.sum(c & ~p)
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        o.update(noise_precision=pr, noise_recall=rc, noise_FPR=fp / (fp + tn), noise_F1=2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return o

def m3(y, lab):  # jak noise_metrics() w e3_noise
    t, p = y == -1, lab == -1
    tp, fp, fn, tn = np.sum(t & p), np.sum(~t & p), np.sum(t & ~p), np.sum(~t & ~p)
    pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=pr, recall=rc, FPR=fp / (fp + tn) if fp + tn else 0.0,
                F1=2 * pr * rc / (pr + rc) if pr + rc else 0.0, ARI=ari(y, lab), ARI_clean=ari(y[~t], lab[~t]),
                n_clusters=len(set(lab.tolist()) - {-1}), noise_pct=100 * float(np.mean(p)))

def fit(g, X):
    t = time.perf_counter(); lab = DPA(**g).fit(X).labels_; return lab, time.perf_counter() - t

def select(z, top=5):
    tune = []
    for g in GRID:
        try: lab, _ = fit(g, z["Xt"]); tune.append((ari(z["yt"], lab), g))
        except Exception as e: print("  blad", g, e)
    tune.sort(key=lambda r: r[0], reverse=True)
    val = []
    for a, g in tune[:top]:
        try: lab, _ = fit(g, z["Xv"]); val.append((ari(z["yv"], lab), a, g))
        except Exception: pass
    best = max(val, key=lambda r: r[0])
    return best[2], best[1], best[0]

mode = sys.argv[1]
rows = []
if mode == "e1":
    for ds in ["iris1M", "blobs1M", "pendigits", "letter", "shuttle", "mnist", "covtype"]:
        t0 = time.time(); z = np.load(D + f"e1_{ds}.npz")
        g, at, av = select(z)
        for r in range(5):
            lab, t = fit(g, z[f"Xs{r}"])
            rows.append(dict(dataset=ds, method="DPA", seed=r, protocol=P, params=str(g), time_s=t,
                             machine="cloud-linux", ARI_tune=at, ARI_val=av, **m1(z[f"ys{r}"], lab)))
        a = [x["ARI"] for x in rows if x["dataset"] == ds]
        print(f"{ds:10s} DPA {g} tune={at:.3f} val={av:.3f} test={np.mean(a):.3f}±{np.std(a):.3f} ({time.time()-t0:.0f} s)", flush=True)
        pd.DataFrame(rows).to_csv(D + "e1_test_DPA.csv", index=False)
else:
    for f in sorted(glob.glob(D + "e3_*.npz")):
        sc = f.split("e3_", 1)[1][:-4]; z = np.load(f)
        g, at, av = select(z)
        lab, _ = fit(g, z["Xs"])
        rows.append(dict(scenario=sc, method="DPA", seed=0, protocol=P, params=str(g), **m3(z["ys"], lab)))
        print(f"{sc:26s} F1={rows[-1]['F1']:.3f} ARI={rows[-1]['ARI']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(D + "e3_test_DPA.csv", index=False)
