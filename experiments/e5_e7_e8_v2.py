# -*- coding: utf-8 -*-
"""
E5 - wrazliwosc na parametry      (Rec. 2, Rec. 3 uw. 7 i 16, Rec. 6: wybor k')
E7 - wymiarowosc z JAKOSCIA        (Rec. 2, Rec. 3 uw. 11 i 15, Rec. 4, Rec. 6)
E8 - rozna gestosc / wielkosc / nakladanie klastrow   (Rec. 2, Rec. 3 uw. 10)

Wersja 2 (24.11.2026): TEN SAM protokol co E1 v2 i E3 v2 (src/protocol.py):
  * trzy rozlaczne czesci rownej wielkosci (E7/E8: min(5 tys., N/4)), kazda z tymi samymi
    proporcjami klas i szumu,
  * strojenie na TUNE -> 5 najlepszych -> walidacja (metody losowe: srednia z 3 ziaren),
  * TEST: 5 powtorzen, kazde na innej warstwowej probce testowej i z innym ziarnem.
  E5 korzysta z tych samych czesci co E1 (te same probki testowe 0, 1, 2 i ziarna 0, 1, 2).
  Stara wersja miala strojenie 5 tys. / test 10 tys. - parametry gestosciowe nie pasowaly.

Uzycie:
    python experiments\\e5_e7_e8_v2.py            # wszystko
    python experiments\\e5_e7_e8_v2.py e7         # tylko wybrana czesc (e5 / e7 / e8)
"""
import ast
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import (DBSCAN, HDBSCAN, Birch, KMeans, MiniBatchKMeans,
                             SpectralClustering)
from sklearn.datasets import make_blobs
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from baselines import DBSCANPP  # noqa: E402
from datasets import load  # noqa: E402
from kscan import KSCAN  # noqa: E402
import e1_benchmark_v2 as e1  # noqa: E402
import progress  # noqa: E402
import protocol as P  # noqa: E402

warnings.filterwarnings("ignore")
RES = e1.RES
N_PART = 5_000                     # E7/E8: strojenie = walidacja = test = min(5 tys., N/4)
E5_REPS = [0, 1, 2]                # E5: probka testowa r z E1 + ziarno r
eps_cands = e1.eps_candidates


def kscan(k, e, mult, N, s, **ext):
    k = min(k, N // 5)
    return KSCAN(k, e, max(2, int(round(mult * N / k))), random_state=s, **ext)


def method_grids(Xt, k, with_spectral=False):
    """{nazwa: (stochastyczna, [(params, fabryka(seed, N))])}"""
    g = {
        "K-Means": (True, [({"k": k}, lambda s, N: KMeans(k, n_init=10, random_state=s))]),
        "GMM": (True, [({"k": k, "cov": c}, lambda s, N, c=c: GaussianMixture(
            k, covariance_type=c, reg_covar=1e-3, random_state=s)) for c in ("full", "diag")]),
        "BIRCH": (False, [({"k": k, "threshold": t}, lambda s, N, t=t: Birch(n_clusters=k, threshold=t))
                          for t in (0.25, 0.5, 1.0, 2.0)]),
        "DBSCAN": (False, [({"eps": e, "min_samples": m}, lambda s, N, e=e, m=m: DBSCAN(eps=e, min_samples=m))
                           for m in (5, 10, 20, 50) for e in eps_cands(Xt, m)]),
        "HDBSCAN": (False, [({"min_cluster_size": c, "min_samples": m},
                             lambda s, N, c=c, m=m: HDBSCAN(min_cluster_size=c, min_samples=m))
                            for c in (10, 25, 50, 100, 250) for m in (None, 5)]),
        "DBSCAN++": (True, [({"eps": e, "min_samples": m, "p": 0.3},
                             lambda s, N, e=e, m=m: DBSCANPP(e, m, 0.3, random_state=s))
                            for m in (5, 10, 20, 50) for e in eps_cands(Xt, m)]),
    }
    if with_spectral:
        g["Spectral"] = (True, [({"k": k, "n_neighbors": nn}, lambda s, N, nn=nn: SpectralClustering(
            k, affinity="nearest_neighbors", n_neighbors=nn, assign_labels="cluster_qr",
            random_state=s, n_jobs=-1)) for nn in (10, 30)])
    ks = []
    n = len(Xt)
    for kk in (500, 1000):
        kk = min(kk, n // 5)
        C = MiniBatchKMeans(kk, n_init=1, random_state=0).fit(Xt).cluster_centers_
        for mult in (0.5, 1, 2, 4):
            for e in eps_cands(C, 5):
                ks.append(({"k_micro": kk, "eps": e, "mass_mult": mult},
                           lambda s, N, kk=kk, e=e, mult=mult: kscan(kk, e, mult, N, s)))
    g["K-SCAN"] = (True, ks)
    return g


def plus_grid(bp):
    """K-SCAN+ = najlepsze parametry K-SCAN + ta sama siatka rozszerzen co w E1."""
    return [({**bp, **ext}, lambda s, N, ext=ext: kscan(bp["k_micro"], bp["eps"], bp["mass_mult"],
                                                       N, s, **ext))
            for ext in e1.KSCAN_PLUS_EXT]


def run_all(X, y, it, iv, tests, k, tag, out, with_spectral=False):
    G = method_grids(X[it], k, with_spectral)
    rows, vrows, best_k = [], [], None
    key = tag.get("scenario", "")
    for name, (stoch, grid) in list(G.items()) + [("K-SCAN+", (True, None))]:
        if name == "K-SCAN+":
            if best_k is None:
                continue
            grid = plus_grid(best_k)
        _, va, te, bp = P.select_and_test(grid, stoch, X, y, it, iv, tests, f"{key} / {name}")
        if name == "K-SCAN":
            best_k = bp
        rows += [{**tag, "method": name, **r} for r in te]
        vrows += [{**tag, "method": name, **r} for r in va]
    P.append(out, rows)
    P.append(out.with_name(out.stem + "_validation.csv"), vrows)
    return rows


def show(rows, key):
    d = pd.DataFrame(rows)
    r = d.groupby("method")["ARI"].mean().sort_values(ascending=False)
    print(f"  {key:30s} " + "  ".join(f"{m}={v:.2f}" for m, v in r.items()), flush=True)


# ======================================================================= E5
def e5():
    """Jedna zmienna na raz wokol parametrow wybranych w E1 (te same probki testowe co E1)."""
    out = RES / "e5_sensitivity.csv"
    P.archive_if_old(RES, ["e5_sensitivity.csv"])
    done = set(pd.read_csv(out)["dataset"]) if out.exists() else set()
    e1test = pd.read_csv(e1.OUT_TEST)
    for ds in e1.ALL_DATASETS:
        if ds in done:
            print(f"[E5] {ds} juz policzone")
            continue
        X, y, it, iv, tests, _ = e1.get_data(ds)
        sel = e1test[(e1test.dataset == ds) & (e1test.seed == 0)].set_index("method")["params"]
        pk = ast.literal_eval(sel["K-SCAN"])
        pdb = ast.literal_eval(sel["DBSCAN"])
        rows = []
        mults = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0]
        for r in E5_REPS:
            Xs, ys = X[tests[r]], y[tests[r]]
            N = len(Xs)
            for var, values in [("eps_mult", mults),
                                ("mass_mult", [0.25, 0.5, 1, 2, 4, 8, 16]),
                                ("k_micro", [100, 250, 500, 1000, 2000, 4000])]:
                progress.status(f"E5 {ds} / K-SCAN / {var} / powtorzenie {r + 1}/{len(E5_REPS)}")
                for v in values:
                    k = v if var == "k_micro" else pk["k_micro"]
                    if var == "k_micro" and k > N // 5:
                        continue                      # k' > N/5 nie ma sensu (komorki < 5 punktow)
                    e = pk["eps"] * (v if var == "eps_mult" else 1)
                    mm = v if var == "mass_mult" else pk["mass_mult"]
                    lab, t = P.fit_labels(lambda s, N_: kscan(k, e, mm, N_, s), r, Xs)
                    rows.append(dict(dataset=ds, method="K-SCAN", param=var, value=v, seed=r,
                                     protocol=P.PROTOCOL, time_s=t, **P.metrics(ys, lab)))
            for var, values in [("eps_mult", mults), ("min_samples", [3, 5, 10, 20, 50, 100, 200])]:
                progress.status(f"E5 {ds} / DBSCAN / {var} / powtorzenie {r + 1}/{len(E5_REPS)}")
                for v in values:
                    e = pdb["eps"] * (v if var == "eps_mult" else 1)
                    ms = int(v if var == "min_samples" else pdb["min_samples"])
                    lab, t = P.fit_labels(lambda s, N_: DBSCAN(eps=e, min_samples=ms), r, Xs)
                    rows.append(dict(dataset=ds, method="DBSCAN", param=var, value=v, seed=r,
                                     protocol=P.PROTOCOL, time_s=t, **P.metrics(ys, lab)))
        P.append(out, rows)
        d = pd.DataFrame(rows)
        e_ = d[d.param == "eps_mult"].groupby(["method", "value"])["ARI"].mean().unstack(0)
        stab = {m: f"{((e_[m] >= 0.95 * e_[m].max()).sum())}/{len(e_)}" for m in e_}
        print(f"[E5] {ds:10s} plateau eps (ARI >= 95% max): " + ", ".join(f"{m}={v}" for m, v in stab.items()),
              flush=True)


# ======================================================================= E7
def e7():
    out = RES / "e7_dimensionality.csv"
    P.archive_if_old(RES, ["e7_dimensionality.csv", "e7_dimensionality_validation.csv"])
    done = set(pd.read_csv(out)["scenario"]) if out.exists() else set()
    scen = [f"blobs_d{d}" for d in (2, 5, 10, 25, 50, 100, 200)] + \
           [f"mnist_pca{d}" for d in (10, 25, 50, 100, 200)]
    mn = None
    for sc in scen:
        if sc in done:
            print(f"[E7] {sc} juz policzone")
            continue
        if sc.startswith("blobs"):
            d = int(sc.split("_d")[1])
            rng = np.random.default_rng(0)
            Xc, yc = make_blobs(28_500, centers=5, n_features=d, cluster_std=1.0,
                                center_box=(-10, 10), random_state=0)
            Xn = rng.uniform(Xc.min(0), Xc.max(0), size=(1_500, d))          # 5% szumu
            X = np.vstack([Xc, Xn])
            y = np.concatenate([yc, -np.ones(1_500, int)])
            k = 5
        else:
            d = int(sc.split("pca")[1])
            if mn is None:
                mn = load("mnist")
            X = PCA(n_components=d, random_state=0).fit_transform(mn[0])
            y, k = mn[1], 10
        X = StandardScaler().fit_transform(X).astype(np.float32)
        it, iv, tests, tab = P.make_splits(y, N_PART, sc)
        # koncentracja odleglosci (Rec. 3 uw. 15): kontrast wzgledny i stosunek NN/sredniej
        Xs = X[tests[0]]
        S = Xs[np.random.default_rng(0).choice(len(Xs), 1000, replace=False)]
        D = np.linalg.norm(S[:, None, :] - S[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        dmin = D.min(1)
        D[np.isinf(D)] = np.nan
        dmax, dmean = np.nanmax(D, 1), np.nanmean(D, 1)
        conc = dict(rel_contrast=float(np.mean((dmax - dmin) / dmin)),
                    nn_to_mean=float(np.mean(dmin / dmean)))
        t0 = time.perf_counter()
        rows = run_all(X, y, it, iv, tests, k, dict(scenario=sc, d=d, **conc), out)
        show(rows, f"[E7] {sc} ({time.perf_counter() - t0:.0f}s)")


# ======================================================================= E8
def e8():
    out = RES / "e8_heterogeneous.csv"
    P.archive_if_old(RES, ["e8_heterogeneous.csv", "e8_heterogeneous_validation.csv"])
    done = set(pd.read_csv(out)["scenario"]) if out.exists() else set()
    scen = {}
    scen["density_var"] = dict(n=[5000, 5000, 5000], std=[0.5, 1.5, 3.0], sep=10)
    scen["size_var"] = dict(n=[12000, 2500, 500], std=[1.0, 1.0, 1.0], sep=8)
    scen["density_size_var"] = dict(n=[11000, 3000, 1000], std=[0.5, 1.5, 3.0], sep=10)
    for sep in (6, 4, 3, 2):
        scen[f"overlap_sep{sep}"] = dict(n=[5000, 5000, 5000], std=[1.0, 1.0, 1.0], sep=sep)
    i = 0
    for sc, cfg in scen.items():
        for d in (2, 10):
            i += 1
            key = f"{sc}_d{d}"
            if key in done:
                print(f"[E8] {key} juz policzone")
                continue
            rng = np.random.default_rng(1000 + i)     # wlasne ziarno -> wznowienie daje te same dane
            centers = np.zeros((3, d))
            centers[1, 0], centers[2, 1] = cfg["sep"], cfg["sep"]
            if sc.startswith("density"):
                centers[2, 1] = cfg["sep"] * 1.5
            Xs_, ys_ = [], []
            for j, (n, sd) in enumerate(zip(cfg["n"], cfg["std"])):
                Xs_.append(rng.normal(centers[j], sd, size=(n, d)))
                ys_.append(np.full(n, j))
            Xc, yc = np.vstack(Xs_), np.concatenate(ys_)
            n_noise = int(0.05 * len(Xc))
            Xn = rng.uniform(Xc.min(0), Xc.max(0), size=(n_noise, d))
            X = StandardScaler().fit_transform(np.vstack([Xc, Xn])).astype(np.float32)
            y = np.concatenate([yc, -np.ones(n_noise, int)])
            it, iv, tests, tab = P.make_splits(y, N_PART, key)
            t0 = time.perf_counter()
            rows = run_all(X, y, it, iv, tests, 3, dict(scenario=key, d=d), out, with_spectral=True)
            show(rows, f"[E8] {key} ({time.perf_counter() - t0:.0f}s)")


def summary():
    for name, path, col in [("E7", RES / "e7_dimensionality.csv", "scenario"),
                            ("E8", RES / "e8_heterogeneous.csv", "scenario")]:
        if not path.exists():
            continue
        d = pd.read_csv(path)
        print(f"\n===== {name}: ARI (TEST, srednia z 5 powtorzen) =====")
        print(d.groupby([col, "method"])["ARI"].mean().unstack().round(3).to_string())
        if "noise_F1" in d:
            print(f"\n===== {name}: F1 wykrywania szumu =====")
            print(d.groupby([col, "method"])["noise_F1"].mean().unstack().round(3).to_string())
    p = RES / "e7_dimensionality.csv"
    if p.exists():
        d = pd.read_csv(p)
        print("\n===== E7: koncentracja odleglosci =====")
        print(d.groupby("scenario")[["d", "rel_contrast", "nn_to_mean"]].first()
               .sort_values(["d"]).round(3).to_string())
    p = RES / "e5_sensitivity.csv"
    if p.exists():
        d = pd.read_csv(p)
        print("\n===== E5: ARI vs mnoznik eps (1.0 = parametr z E1) =====")
        print(d[d.param == "eps_mult"].groupby(["dataset", "method", "value"])["ARI"].mean()
               .unstack("value").round(3).to_string())
        print("\n===== E5: K-SCAN ARI vs MinPts (mass_mult) =====")
        print(d[(d.param == "mass_mult")].groupby(["dataset", "value"])["ARI"].mean()
               .unstack("value").round(3).to_string())
        print("\n===== E5: K-SCAN ARI vs k' =====")
        print(d[(d.param == "k_micro")].groupby(["dataset", "value"])["ARI"].mean()
               .unstack("value").round(3).to_string())
        print("\n===== E5: DBSCAN ARI vs min_samples =====")
        print(d[(d.param == "min_samples")].groupby(["dataset", "value"])["ARI"].mean()
               .unstack("value").round(3).to_string())


if __name__ == "__main__":
    parts = sys.argv[1:] or ["e5", "e7", "e8"]
    progress.start(60)
    if "e5" in parts:
        e5()
    if "e7" in parts:
        e7()
    if "e8" in parts:
        e8()
    summary()
