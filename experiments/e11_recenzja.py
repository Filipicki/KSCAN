# -*- coding: utf-8 -*-
"""
E11 - dodatkowe obliczenia na potrzeby recenzji wewnetrznej (01.12.2026).

Czesci (domyslnie wszystkie, w tej kolejnosci):
  D  promienie komorek K-SCAN wzgledem eps na 7 zbiorach          -> results/e11_promienie.csv   (~2 min)
  A  K-SCAN / K-SCAN+ / K-Means / HDBSCAN na PELNYCH zbiorach      -> results/e11_pelne_zbiory.csv (~10-20 min)
  B  HDBSCAN z szeroka siatka (eom/leaf, cluster_selection_epsilon) -> results/e11_hdbscan_*.csv    (~1 h)
  C  metody bazowe: BIRCH + wazony DBSCAN na lisciach CF,
     probka + DBSCAN + przypisanie 1-NN                            -> results/e11_bazowe_*.csv     (~1 h)

B i C uzywaja DOKLADNIE tego samego protokolu i tych samych czesci danych co E1
(src/protocol.py, e1_benchmark_v2.get_data). Parametry K-SCAN / K-SCAN+ w A i D pochodza z E1
(results/e1_test.csv). Skrypt mozna przerwac i uruchomic ponownie - policzone pozycje pomija.

Uzycie (PowerShell, w folderze KSCAN, z aktywnym .venv):
    python experiments\\e11_recenzja.py              # wszystko
    python experiments\\e11_recenzja.py --parts D A  # tylko wybrane czesci
"""
from __future__ import annotations

import argparse
import ast
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, Birch, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import e1_benchmark_v2 as e1  # noqa: E402  (get_data, eps_candidates - te same czesci co w E1)
import progress  # noqa: E402
from datasets import load  # noqa: E402
from kscan import KSCAN  # noqa: E402
from protocol import append, metrics, select_and_test  # noqa: E402

warnings.filterwarnings("ignore")
RES = ROOT / "results"
E1_TEST = RES / "e1_test.csv"
DATASETS = ["iris1M", "blobs1M", "pendigits", "letter", "shuttle", "mnist", "covtype"]
EPS_Q = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


# ----------------------------------------------------------------- pomocnicze
def e1_params(ds, method):
    d = pd.read_csv(E1_TEST)
    r = d[(d.dataset == ds) & (d.method == method) & (d.seed == 0)]
    return ast.literal_eval(r["params"].iloc[0])


def kscan_from(p, n, seed):
    ext = {k: v for k, v in p.items() if k not in ("k_micro", "eps", "mass_mult")}
    k = int(min(p["k_micro"], n // 5))
    return KSCAN(n_micro_clusters=k, eps=p["eps"], min_samples=max(2, int(round(p["mass_mult"] * n / k))),
                 random_state=seed, **ext)


def done(path, cols):
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    return set(map(tuple, d[cols].astype(str).values.tolist()))


def kdist_quantiles(Z, k=5, seed=0):
    rng = np.random.default_rng(seed)
    S = Z[rng.choice(len(Z), min(3000, len(Z)), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=min(k + 1, len(S))).fit(S).kneighbors(S)
    return np.quantile(d[:, -1], EPS_Q)


def full_data(ds):
    """Pelny zbior, przetworzony tak samo jak w E1 (standaryzacja, MNIST: PCA 50)."""
    if ds in ("blobs1M", "iris1M"):
        f = "iris_1M_noise.csv" if ds == "blobs1M" else "iris_1M_kde.csv"
        df = pd.read_csv(ROOT / "data" / f)
        X = StandardScaler().fit_transform(df.iloc[:, :4].values).astype(np.float32)
        return X, df["target"].values.astype(int)
    X, y = load(ds)
    if ds == "mnist":
        X = PCA(n_components=50, random_state=0).fit_transform(X).astype(np.float32)
    return X, y


# ----------------------------------------------------------------- metody bazowe (czesc C)
class BirchWeightedDBSCAN:
    """BIRCH (n_clusters=None) -> liscie CF z wagami (liczba punktow) -> wazony DBSCAN na srodkach
    lisci -> propagacja etykiet. eps = kwantyl q odleglosci srodka od 5. najblizszego srodka,
    MinPts = mass_mult * srednia masa liscia (te same reguly co w K-SCAN)."""

    def __init__(self, threshold, q, mass_mult):
        self.threshold, self.q, self.mass_mult = threshold, q, mass_mult

    def fit(self, X):
        b = Birch(threshold=self.threshold, n_clusters=None).fit(X)
        C = b.subcluster_centers_
        micro = b.predict(X)
        w = np.bincount(micro, minlength=len(C)).astype(float)
        if len(C) < 7:
            self.labels_ = np.zeros(len(X), int)
            return self
        dk, _ = NearestNeighbors(n_neighbors=min(6, len(C))).fit(C).kneighbors(C)
        eps = float(np.quantile(dk[:, -1], self.q))
        ms = max(2, int(round(self.mass_mult * len(X) / len(C))))
        meta = DBSCAN(eps=eps, min_samples=ms).fit(C, sample_weight=w).labels_
        self.labels_ = meta[micro]
        self.n_leaves_ = len(C)
        return self


class SampleDBSCAN1NN:
    """Losowa probka m punktow -> zwykly DBSCAN na probce -> kazdy punkt dostaje etykiete
    najblizszego punktu probki (1-NN). eps = kwantyl q odleglosci do 5. sasiada w probce."""

    def __init__(self, m, q, min_samples, random_state=0):
        self.m, self.q, self.min_samples, self.random_state = m, q, min_samples, random_state

    def fit(self, X):
        rng = np.random.default_rng(self.random_state)
        idx = rng.choice(len(X), min(self.m, len(X)), replace=False)
        S = X[idx]
        dk, _ = NearestNeighbors(n_neighbors=6).fit(S).kneighbors(S)
        eps = float(np.quantile(dk[:, -1], self.q))
        lab_s = DBSCAN(eps=eps, min_samples=self.min_samples).fit(S).labels_
        _, j = NearestNeighbors(n_neighbors=1).fit(S).kneighbors(X)
        self.labels_ = lab_s[j[:, 0]]
        return self


# ----------------------------------------------------------------- czesc D
def part_D():
    out = RES / "e11_promienie.csv"
    have = done(out, ["dataset", "method"])
    for ds in DATASETS:
        X, y, it, iv, tests, _ = e1.get_data(ds)
        Xs = X[tests[0]]
        for meth in ("K-SCAN", "K-SCAN+"):
            if (ds, meth) in have:
                continue
            progress.status(f"D promienie: {ds} / {meth}")
            p = e1_params(ds, meth)
            m = kscan_from(p, len(Xs), 0).fit(Xs)
            dist = np.linalg.norm(Xs - m.micro_centroids_[m.micro_labels_], axis=1)
            k = len(m.micro_centroids_)
            r_max = np.zeros(k)
            np.maximum.at(r_max, m.micro_labels_, dist)
            r_mean = np.bincount(m.micro_labels_, weights=dist, minlength=k) / np.maximum(m.weights_, 1)
            used = m.weights_ > 0
            eps = p["eps"]
            frac_pts_big = float(m.weights_[used & (r_max > eps / 2)].sum() / len(Xs))
            row = dict(dataset=ds, method=meth, N=len(Xs), k_micro=k, eps=eps,
                       pts_per_cell=len(Xs) / k,
                       rmax_over_eps_median=float(np.median(r_max[used] / eps)),
                       rmax_over_eps_p90=float(np.quantile(r_max[used] / eps, 0.9)),
                       rmean_over_eps_median=float(np.median(r_mean[used] / eps)),
                       cells_rmax_gt_half_eps=float(np.mean(r_max[used] > eps / 2)),
                       points_in_cells_rmax_gt_half_eps=frac_pts_big,
                       ARI=adjusted_rand_score(y[tests[0]], m.labels_))
            append(out, [row])
            print(f"[D] {ds:9s} {meth:8s} k'={k:5d} mediana r_max/eps={row['rmax_over_eps_median']:.2f} "
                  f"p90={row['rmax_over_eps_p90']:.2f} komorki r_max>eps/2: {100*row['cells_rmax_gt_half_eps']:.0f}%")


# ----------------------------------------------------------------- czesc A
def part_A():
    out = RES / "e11_pelne_zbiory.csv"
    have = done(out, ["dataset", "method", "seed"])
    for ds in ["pendigits", "letter", "shuttle", "mnist", "covtype"]:
        X, y = full_data(ds)
        k_true = len(set(y.tolist()) - {-1})
        n = len(X)
        runs = []
        for meth in ("K-SCAN+", "K-SCAN"):
            p = e1_params(ds, meth)
            runs += [(meth, s, (lambda s, p=p: kscan_from(p, n, s)), str(p)) for s in (0, 1, 2)]
        runs += [("K-Means", s, (lambda s: KMeans(k_true, n_init=3, random_state=s)), f"k={k_true}")
                 for s in (0, 1, 2)]
        if n <= 60_000:   # HDBSCAN na pelnym MNIST (70 tys. x 50) i Covertype trwa zbyt dlugo
            ph = e1_params(ds, "HDBSCAN")
            runs.append(("HDBSCAN", 0, (lambda s, ph=ph: HDBSCAN(**ph)), str(ph)))
        for meth, s, fac, ptxt in runs:
            if (ds, meth, str(s)) in have:
                continue
            progress.status(f"A pelne zbiory: {ds} (N={n}) / {meth} / ziarno {s}")
            t0 = time.perf_counter()
            m = fac(s).fit(X)
            t = time.perf_counter() - t0
            lab = np.asarray(m.labels_)
            row = dict(dataset=ds, method=meth, seed=s, N=n, params=ptxt, time_s=t, **metrics(y, lab))
            if isinstance(m, KSCAN):
                row["pts_per_cell"] = n / len(m.micro_centroids_)
            append(out, [row])
            print(f"[A] {ds:9s} N={n:6d} {meth:8s} ziarno {s}: ARI={row['ARI']:.3f} "
                  f"klastry={row['n_clusters']} szum={row['noise_pct']:.1f}% czas={t:.1f}s")


# ----------------------------------------------------------------- czesci B i C (protokol E1)
def run_protocol(tag, method, make_grid, stoch, datasets=DATASETS):
    out_test = RES / f"e11_{tag}_test.csv"
    out_tune = RES / f"e11_{tag}_tuning.csv"
    out_val = RES / f"e11_{tag}_validation.csv"
    have = done(out_test, ["dataset", "method"])
    for ds in datasets:
        if (ds, method) in have:
            continue
        X, y, it, iv, tests, _ = e1.get_data(ds)
        grid = make_grid(X[it])
        t0 = time.perf_counter()
        tune, val, test, best = select_and_test(grid, stoch, X, y, it, iv, tests, label=f"{tag}: {ds} / {method}")
        for rows in (tune, val, test):
            for r in rows:
                r.update(dataset=ds, method=method)
        append(out_tune, tune)
        append(out_val, val)
        append(out_test, test)
        a = [r["ARI"] for r in test if "ARI" in r]
        print(f"[{tag}] {ds:9s} {method:22s} ARI_test={np.mean(a):.3f} +- {np.std(a):.3f}  "
              f"({len(grid)} konf., {time.perf_counter() - t0:.0f} s)  najlepsze: {best}")


def hdbscan_grid(Xt):
    qs = kdist_quantiles(Xt)
    cse = [0.0, round(float(qs[1]), 4), round(float(qs[4]), 4)]   # 0, kwantyl 10% i 50% odleglosci do 5. sasiada
    g = []
    for mcs in (10, 25, 50, 100, 250, 500):
        for ms in (None, 5, 15):
            for meth in ("eom", "leaf"):
                for e in cse:
                    p = dict(min_cluster_size=mcs, min_samples=ms, cluster_selection_method=meth,
                             cluster_selection_epsilon=e)
                    g.append((p, lambda s, N, p=p: HDBSCAN(**p)))
    return g


def birch_grid(Xt):
    return [(dict(threshold=t, q=q, mass_mult=m), lambda s, N, t=t, q=q, m=m: BirchWeightedDBSCAN(t, q, m))
            for t in (0.1, 0.25, 0.5, 1.0, 2.0) for m in (0.5, 1, 2, 4) for q in EPS_Q]


def birch_threshold_for_leaves(Xt, target, iters=14):
    """Prog BIRCH dobrany bisekcja tak, by czesc strojaca dala ok. `target` lisci CF."""
    lo, hi = 0.0, float(np.linalg.norm(Xt.max(0) - Xt.min(0)))
    for _ in range(iters):
        mid = (lo + hi) / 2
        n = len(Birch(threshold=mid, n_clusters=None).fit(Xt).subcluster_centers_)
        if n > target:
            lo = mid
        else:
            hi = mid
    return round(hi, 4)


def birch_grid_ext(Xt):
    """Siatka rozszerzona: progi bezwzgledne z birch_grid + progi kalibrowane na liczbe lisci
    250/500/1000/2000 (rzad wielkosci k' w K-SCAN)."""
    th = sorted(set([0.1, 0.25, 0.5, 1.0, 2.0] + [birch_threshold_for_leaves(Xt, L) for L in (250, 500, 1000, 2000)]))
    print("  progi BIRCH:", th)
    return [(dict(threshold=t, q=q, mass_mult=m), lambda s, N, t=t, q=q, m=m: BirchWeightedDBSCAN(t, q, m))
            for t in th for m in (0.5, 1, 2, 4) for q in EPS_Q]


class DBSCANPPAuthors:
    """DBSCAN++ z oryginalnego kodu autorow (github.com/jenniferjang/dbscanpp, Cython/C++),
    wariant init='uniform', cluster_outliers=False (punkty dalej niz eps od rdzenia = szum).
    Autorzy losuja m = p * N^(d/(d+4)) punktow; przeliczamy p tak, by m = ceil(p_nasze * N),
    czyli ta sama liczba kandydatow co w siatce E1."""

    def __init__(self, eps, min_samples, p, random_state=0):
        self.eps, self.min_samples, self.p, self.random_state = eps, min_samples, p, random_state

    def fit(self, X):
        import math
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external" / "dbscanpp"))
        from DBSCANPP import DBSCANPP
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, d = X.shape
        m = max(1, int(np.ceil(self.p * n)))
        pa = m / math.pow(n, d / (d + 4.0)) * 1.0000001
        np.random.seed(self.random_state)
        self.labels_ = np.asarray(DBSCANPP(pa, self.eps, self.eps, self.min_samples)
                                  .fit_predict(X, init="uniform", cluster_outliers=False))
        return self


def dbscanpp_authors_grid(Xt):
    g = []
    for ms in [5, 10, 20, 50]:
        for e in e1.eps_candidates(Xt, ms):
            for p in [0.1, 0.3]:
                g.append(({"eps": e, "min_samples": ms, "p": p},
                          lambda s, N, e=e, ms=ms, p=p: DBSCANPPAuthors(e, ms, p, s)))
    return g


def part_F():
    run_protocol("dbscanpp_autorzy", "DBSCAN++ (kod autorow)", dbscanpp_authors_grid, stoch=True)


def part_E():
    run_protocol("bazowe", "BIRCH + wazony DBSCAN (siatka rozszerzona)", birch_grid_ext, stoch=False)


def sample_grid(Xt):
    return [(dict(m=mm, q=q, min_samples=ms), lambda s, N, mm=mm, q=q, ms=ms: SampleDBSCAN1NN(mm, q, ms, s))
            for mm in (500, 1000) for ms in (3, 5, 10, 20) for q in EPS_Q]


def part_B():
    run_protocol("hdbscan", "HDBSCAN (szeroka siatka)", hdbscan_grid, stoch=False)


def part_C():
    run_protocol("bazowe", "BIRCH + wazony DBSCAN", birch_grid, stoch=False)
    run_protocol("bazowe", "Probka + DBSCAN + 1-NN", sample_grid, stoch=True)


# ----------------------------------------------------------------- podsumowanie
def summary():
    print("\n================ PODSUMOWANIE E11 ================")
    f = RES / "e11_promienie.csv"
    if f.exists():
        d = pd.read_csv(f)
        print("\n[D] promienie komorek / eps (czesc testowa 0, parametry z E1)")
        print(d[["dataset", "method", "k_micro", "pts_per_cell", "rmax_over_eps_median", "rmax_over_eps_p90",
                 "rmean_over_eps_median", "cells_rmax_gt_half_eps"]].round(3).to_string(index=False))
    f = RES / "e11_pelne_zbiory.csv"
    if f.exists():
        d = pd.read_csv(f)
        print("\n[A] pelne zbiory - srednia z ziaren")
        print(d.groupby(["dataset", "method"])[["N", "ARI", "ARI_clean", "n_clusters", "noise_pct", "time_s"]]
              .mean().round(3).to_string())
    for tag in ("hdbscan", "bazowe"):
        f = RES / f"e11_{tag}_test.csv"
        if f.exists():
            d = pd.read_csv(f)
            print(f"\n[{tag}] ARI na czesci testowej (srednia z 5 powtorzen)")
            p = d.pivot_table(index="method", columns="dataset", values="ARI", aggfunc="mean")
            p["srednie"] = p.mean(axis=1)
            print(p.round(3).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["D", "A", "B", "C"])
    args = ap.parse_args()
    progress.start(60)
    t0 = time.perf_counter()
    for p in args.parts:
        {"A": part_A, "B": part_B, "C": part_C, "D": part_D, "E": part_E, "F": part_F}[p.upper()]()
    summary()
    print(f"\nGotowe w {(time.perf_counter() - t0) / 60:.0f} min. Wyniki: results\\e11_*.csv")


if __name__ == "__main__":
    main()
