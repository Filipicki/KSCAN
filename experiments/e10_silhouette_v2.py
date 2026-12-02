# -*- coding: utf-8 -*-
"""
E10: wspolczynnik silhouette PRZED i PO usunieciu szumu + odsetek usunietych punktow
(Rec. 3 uw. 14; Rec. 2; Rec. 6 - silhouette nie jako glowna miara) oraz DBCV
(Density-Based Clustering Validation, miara wewnetrzna przeznaczona dla metod gestosciowych).

Wersja 2 (24.11.2026): parametry wybrane w E1 v2, liczone na TYCH SAMYCH 5 probkach testowych
co E1 (powtorzenie r = probka testowa r + ziarno r); w tabeli srednia z 5 powtorzen.
  silhouette_all   - wszystkie punkty, szum (-1) traktowany jako osobna etykieta
  silhouette_clean - tylko punkty nieoznaczone jako szum
  removed_pct      - procent punktow oznaczonych jako szum
  DBCV             - na probie 3000 punktow bez szumu (biblioteka hdbscan)
Silhouette liczony na probie 5000 punktow (koszt O(n^2)).
Wynik: results/e10_silhouette.csv (wszystkie powtorzenia) i e10_silhouette_summary.csv (srednie)
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
import e1_benchmark_v2 as e1  # noqa: E402
import progress  # noqa: E402
import protocol as P  # noqa: E402

warnings.filterwarnings("ignore")
OUT = e1.RES / "e10_silhouette.csv"
OUT_SUM = e1.RES / "e10_silhouette_summary.csv"


def dbcv(X, lab):
    # hdbscan.validity_index zwraca NaN/blad, gdy w probie jest klaster z <3 punktami
    # -> takie mikro-klastry pomijamy (dotyczy tylko oceny, nie etykiet)
    u, c = np.unique(lab, return_counts=True)
    keep = np.isin(lab, u[c >= 3])
    X, lab = X[keep], lab[keep]
    if len(np.unique(lab)) < 2:
        return np.nan
    try:
        from hdbscan.validity import validity_index
        return float(validity_index(X.astype(np.float64), lab))
    except Exception:
        return np.nan


def main():
    P.archive_if_old(e1.RES, ["e10_silhouette.csv", "e10_silhouette_summary.csv"])
    progress.start(60)
    test = pd.read_csv(e1.OUT_TEST)
    done = set(zip(*[pd.read_csv(OUT)[c] for c in ("dataset", "method")])) if OUT.exists() else set()
    for ds in e1.ALL_DATASETS:
        X, y, it, iv, tests, _ = e1.get_data(ds)
        k_true = len(set(y[it].tolist()) - {-1})
        G = e1.grids(X[it], k_true)
        for meth, (stoch, grid) in G.items():
            if (ds, meth) in done:
                print(f"  {ds:10s} {meth:16s} juz policzone")
                continue
            sel = test[(test.dataset == ds) & (test.method == meth) & (test.seed == 0)]
            if sel.empty:
                continue
            if meth == "K-SCAN+":
                grid = e1.kscan_plus_grid(ds)
            match = [g for g in grid if str(g[0]) == sel["params"].iloc[0]]
            if not match:
                print(f"  {ds}/{meth}: nie znaleziono parametrow - pomijam")
                continue
            rows = []
            for r, its in zip(e1.SEEDS, tests):
                progress.status(f"{ds} / {meth} - powtorzenie {r + 1}/{len(tests)}")
                Xs = X[its]
                m = e1.build(match[0][1], r, len(Xs))
                m.fit(Xs)
                lab = e1.labels_of(m, Xs)
                idx = np.random.default_rng(r).choice(len(Xs), min(5000, len(Xs)), replace=False)
                L, Z = lab[idx], Xs[idx]
                noise = L == -1
                k_all = len(set(L.tolist()))
                k_cln = len(set(L[~noise].tolist()))
                s_all = silhouette_score(Z, L) if 1 < k_all < len(L) else np.nan
                s_cln = (silhouette_score(Z[~noise], L[~noise])
                         if 1 < k_cln < (~noise).sum() else np.nan)
                j = np.flatnonzero(~noise)[:3000]
                rows.append(dict(dataset=ds, method=meth, seed=r, protocol=P.PROTOCOL,
                                 silhouette_all=s_all, silhouette_clean=s_cln,
                                 removed_pct=100 * float(np.mean(lab == -1)),
                                 DBCV=dbcv(Z[j], L[j]) if k_cln > 1 else np.nan,
                                 n_clusters=len(set(lab.tolist()) - {-1})))
            P.append(OUT, rows)
            d = pd.DataFrame(rows)
            print(f"  {ds:10s} {meth:16s} sil_all={d.silhouette_all.mean():+.3f} "
                  f"sil_clean={d.silhouette_clean.mean():+.3f} usunieto={d.removed_pct.mean():.1f}% "
                  f"DBCV={d.DBCV.mean():+.3f}", flush=True)
    summary()


def summary():
    d = pd.read_csv(OUT)
    cols = ["silhouette_all", "silhouette_clean", "removed_pct", "DBCV", "n_clusters"]
    s = d.groupby(["dataset", "method"])[cols].mean().round(3)
    s.to_csv(OUT_SUM)
    print("\n===== E10: silhouette (wszystkie | bez szumu), % usunietych, DBCV - srednie z 5 powtorzen =====")
    for col in cols[:4]:
        print(f"\n--- {col} ---")
        print(s[col].unstack("dataset").round(3).to_string())


if __name__ == "__main__":
    main()
