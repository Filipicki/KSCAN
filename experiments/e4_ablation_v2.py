# -*- coding: utf-8 -*-
"""
E4: ablacja K-SCAN (Rec. 4 - "jaki jest wklad kazdego elementu").
Wersja 2 (24.11.2026): TEN SAM protokol i TE SAME czesci danych co E1 v2
(warstwowy podzial strojenie / walidacja / test, rowne rozmiary, 5 najlepszych z TUNE
-> walidacja na 3 ziarnach, 5 powtorzen testu na roznych probkach) - src/protocol.py.

Warianty:
  A0 DBSCAN (bez kompresji)        - wiersze z E1 (te same probki testowe i ziarna)
  A1 losowe centra zamiast K-Means - k' losowych punktow + wagi Voronoia
  A2 bez wag                       - DBSCAN na centroidach bez sample_weight
  A3 K-SCAN (artykul)              - wiersze z E1
  A4 + weryfikacja punktowa        - point_outlier_factor
  A5 + odzysk brzegow              - reassign_noise
  A6 + scalanie malych klastrow    - min_cluster_frac
  A7 + prog wagi rdzenia           - min_core_weight
  A8 K-SCAN+ (wszystko)            - wiersze z E1
A1, A2: pelna siatka (jak K-SCAN w E1). A4-A7: jedno rozszerzenie wokol parametrow
K-SCAN wybranych w E1.

Uzycie:  python experiments\\e4_ablation_v2.py [--datasets iris1M pendigits ...]
Wynik:   results/e4_ablation.csv, e4_ablation_tuning.csv, e4_ablation_validation.csv,
         results/figures/e4_ablation.png/.pdf
"""
import argparse
import ast
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
import e1_benchmark_v2 as e1  # noqa: E402
from kscan import KSCAN  # noqa: E402
import progress  # noqa: E402
import protocol as P  # noqa: E402

warnings.filterwarnings("ignore")
OUT = e1.RES / "e4_ablation.csv"
OUT_TUNE = e1.RES / "e4_ablation_tuning.csv"
OUT_VAL = e1.RES / "e4_ablation_validation.csv"
ORDER = ["A0 DBSCAN (no compression)", "A1 random centres", "A2 unweighted",
         "A3 K-SCAN", "A4 + point check", "A5 + border recovery", "A6 + merge small",
         "A7 + min core weight", "A8 K-SCAN+ (all)"]
FROM_E1 = {"DBSCAN": "A0 DBSCAN (no compression)", "K-SCAN": "A3 K-SCAN",
           "K-SCAN+": "A8 K-SCAN+ (all)"}


class KSCANRandom(KSCAN):
    """K-SCAN z losowymi centrami zamiast Mini-Batch K-Means (etap 1)."""

    def fit(self, X, y=None):
        X = check_array(X, dtype=[np.float64, np.float32])
        n = X.shape[0]
        k = int(min(self.n_micro_clusters, n))
        rng = np.random.default_rng(self.random_state)
        C = X[rng.choice(n, k, replace=False)]
        self.micro_centroids_ = C
        self.micro_labels_ = NearestNeighbors(n_neighbors=1).fit(C).kneighbors(X)[1][:, 0]
        self.weights_ = np.bincount(self.micro_labels_, minlength=k)
        self.dbscan_ = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        self.dbscan_.fit(C, sample_weight=self.weights_ if self.weighted else None)
        self.meta_labels_ = self.dbscan_.labels_.copy()
        self.labels_ = self._propagate(X, self.micro_labels_)
        self.n_clusters_ = int(len(set(self.labels_.tolist()) - {-1}))
        return self


def ms_of(mult, N, k):
    return max(2, int(round(mult * N / min(k, N // 5))))


def variant_grids(Xt, best):
    """{wariant: [(params, fac(seed, N))]} - wszystkie warianty sa losowe (ziarno)."""
    n = len(Xt)
    g = {}
    a1 = []
    for k in [500, 1000]:
        k_eff = min(k, n // 5)
        C = Xt[np.random.default_rng(0).choice(n, k_eff, replace=False)]
        for mult in [0.5, 1, 2, 4]:
            for e in e1.eps_candidates(C, 5):
                a1.append(({"k_micro": k_eff, "eps": e, "mass_mult": mult},
                           lambda s, N, k=k_eff, e=e, mult=mult:
                           KSCANRandom(min(k, N // 5), e, ms_of(mult, N, k), random_state=s)))
    g["A1 random centres"] = a1
    a2 = []
    for k in [500, 1000]:
        k_eff = min(k, n // 5)
        C = MiniBatchKMeans(k_eff, n_init=1, random_state=0).fit(Xt).cluster_centers_
        for ms in [2, 3, 5, 10, 20]:          # MinPts liczone w CENTROIDACH (brak wag)
            for e in e1.eps_candidates(C, ms):
                a2.append(({"k_micro": k_eff, "eps": e, "min_samples": ms},
                           lambda s, N, k=k_eff, e=e, ms=ms:
                           KSCAN(min(k, N // 5), e, ms, weighted=False, random_state=s)))
    g["A2 unweighted"] = a2

    def ks(ext):
        return lambda s, N, ext=ext: KSCAN(min(best["k_micro"], N // 5), best["eps"],
                                           ms_of(best["mass_mult"], N, best["k_micro"]),
                                           random_state=s, **ext)
    g["A4 + point check"] = [({**best, "point_outlier_factor": f}, ks({"point_outlier_factor": f}))
                             for f in [1.0, 2.0, 4.0]]
    g["A5 + border recovery"] = [({**best, "reassign_noise": True}, ks({"reassign_noise": True}))]
    g["A6 + merge small"] = [({**best, "min_cluster_frac": m}, ks({"min_cluster_frac": m}))
                             for m in [0.005, 0.01, 0.02]]
    g["A7 + min core weight"] = [({**best, "min_core_weight": c}, ks({"min_core_weight": c}))
                                 for c in [0.25, 0.5, 1.0]]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=e1.ALL_DATASETS)
    args = ap.parse_args()
    P.archive_if_old(e1.RES, ["e4_ablation.csv", "e4_ablation_tuning.csv", "e4_ablation_validation.csv"])
    progress.start(60)
    e1t = pd.read_csv(e1.OUT_TEST)
    if "protocol" not in e1t or (e1t["protocol"] != P.PROTOCOL).any():
        sys.exit("e1_test.csv nie jest z nowego protokolu - najpierw E1 v2")
    done = set(pd.read_csv(OUT)["dataset"]) if OUT.exists() else set()
    for ds in args.datasets:
        if ds in done:
            print(f"{ds}: juz policzone - pomijam")
            continue
        print(f"\n=== {ds} ===")
        X, y, it, iv, tests, _ = e1.get_data(ds)
        rows, trows, vrows = [], [], []
        # A0, A3, A8: dokladnie te same wiersze testu co w E1
        for meth, name in FROM_E1.items():
            s = e1t[(e1t.dataset == ds) & (e1t.method == meth)].copy()
            s = s.drop(columns=["method"]).assign(variant=name)
            rows += s.to_dict("records")
            print(f"  {name:28s} (z E1)  TEST ARI={s['ARI'].mean():.3f}")
        best = ast.literal_eval(e1t[(e1t.dataset == ds) & (e1t.method == "K-SCAN")]["params"].iloc[0])
        for name, grid in variant_grids(X[it], best).items():
            t0 = time.perf_counter()
            tu, va, te, bp = P.select_and_test(grid, True, X, y, it, iv, tests, f"{ds} / {name}")
            tag = dict(dataset=ds, variant=name)
            trows += [{**tag, **r} for r in tu]
            vrows += [{**tag, **r} for r in va]
            rows += [{**tag, **r} for r in te]
            a = [r["ARI"] for r in te if "ARI" in r]
            print(f"  {name:28s} TEST ARI={np.mean(a):.3f}±{np.std(a):.3f}  "
                  f"({len(grid)} konf., {time.perf_counter() - t0:.0f} s)")
        P.append(OUT, rows)
        P.append(OUT_TUNE, trows)
        P.append(OUT_VAL, vrows)
    summary()


def summary():
    d = pd.read_csv(OUT)
    if "error" in d:
        d = d[d["error"].isna()]
    print("\n===== E4: ablacja - ARI (srednia z 5 powtorzen, TEST) =====")
    piv = d.pivot_table(index="variant", columns="dataset", values="ARI", aggfunc="mean")
    piv = piv.reindex([v for v in ORDER if v in piv.index])
    piv["mean"] = piv.mean(axis=1)
    print(piv.round(3).to_string())
    if "noise_F1" in d:
        print("\n----- noise F1 (zbiory ze znanym szumem) -----")
        p2 = d.pivot_table(index="variant", columns="dataset", values="noise_F1", aggfunc="mean")
        print(p2.reindex([v for v in ORDER if v in p2.index]).round(3).to_string())
    print("\n----- liczba klastrow -----")
    p3 = d.pivot_table(index="variant", columns="dataset", values="n_clusters", aggfunc="mean")
    print(p3.reindex([v for v in ORDER if v in p3.index]).round(1).to_string())
    figure(d)


def figure(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    piv = d.pivot_table(index="dataset", columns="variant", values="ARI", aggfunc="mean")
    piv = piv[[v for v in ORDER if v in piv.columns]]
    piv = piv.reindex([x for x in e1.ALL_DATASETS if x in piv.index])
    cols = ["#8a8985", "#eda100", "#e87ba4", "#2a78d6", "#7fb2ea", "#1baf7a", "#6250d6", "#eb6834",
            "#0b3f80"]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(piv))
    w = 0.8 / piv.shape[1]
    for i, v in enumerate(piv.columns):
        ax.bar(x + (i - piv.shape[1] / 2 + 0.5) * w, piv[v].values, w * 0.9,
               color=cols[ORDER.index(v)], label=v)
    ax.set_xticks(x)
    ax.set_xticklabels(piv.index)
    ax.set_ylabel("ARI (TEST, mean of 5 repetitions)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    out = e1.RES / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "e4_ablation.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "e4_ablation.pdf", bbox_inches="tight")
    print(f"\nzapisano {out / 'e4_ablation.png'}")


if __name__ == "__main__":
    main()
