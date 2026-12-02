# -*- coding: utf-8 -*-
"""
E1: glowny benchmark jakosci - wszystkie metody, wszystkie zbiory, te same zasady.
(Rec. 2, Rec. 3 uw. 3/4/5/9/16, Rec. 4, Rec. 6, Rec. 7)

Protokol (wersja 2, 22.11.2026 - podzial z zachowaniem proporcji klas, Rec. 4)
--------
* Wszystkie trzy czesci maja TE SAMA liczbe punktow (min(10 tys., N/4)): eps i min_samples
  metod gestosciowych zaleza od N, wiec inny rozmiar testu falszowalby wynik (blad starego
  protokolu: strojenie 10 tys. / test 20 tys.).
* Kazdy zbior dzielimy na TRZY ROZLACZNE czesci, KAZDA z tymi samymi proporcjami
  klas (takze szumu) co caly zbior (src/splits.py):
    STROJENIE (TUNE, do 10 tys.) - przeszukanie siatki parametrow,
    WALIDACJA (VAL,  do 10 tys.) - wybor koncowych parametrow sposrod 5 najlepszych z TUNE;
                                   metody losowe: srednie ARI z 3 ziaren (odporny wybor),
    TEST      (do 10 tys.)       - wynik koncowy; 5 powtorzen, kazde na innej probce
                                    testowej (warstwowej) z puli rozlacznej z TUNE i VAL
                                    i z innym ziarnem losowania (0-4).
  Liczebnosci klas w kazdej czesci -> results/e1_splits.csv (tabela do artykulu).
  Wszystkie metody dostaja DOKLADNIE te same punkty. Skalowanie do pelnego N - E6.
* Hiperparametry: siatka (GRIDS ponizej), kryterium ARI. Metody wymagajace k dostaja
  prawdziwa liczbe klas (uprzywilejowanie - opisac).
* TEST: wszystkie metody 5 powtorzen (rozne probki testowe), wiec tez metody
  deterministyczne maja odchylenie standardowe i przedzial ufnosci.
* Metryki: ARI (szum przewidziany = osobna etykieta), ARI_clean (tylko punkty
  nie-szumowe wg ground truth), NMI, liczba klastrow, % szumu, czas, pamiec.
* MNIST: PCA do 50 wymiarow (standard przy metodach odleglosciowych; opisac).
* Wyniki dopisywane na biezaco -> przerwany skrypt mozna wznowic.

Uzycie:
    python experiments\\e1_benchmark.py                       # wszystko
    python experiments\\e1_benchmark.py --datasets pendigits  # wybrane zbiory
    python experiments\\e1_benchmark.py --methods K-SCAN DBSCAN
"""
import argparse
import sys
import time
import tracemalloc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import (DBSCAN, HDBSCAN, OPTICS, Birch, KMeans,
                             MiniBatchKMeans, SpectralClustering)
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baselines import DBSCANPP, GMMOutlier, KMeansOutlier  # noqa: E402
from rho_dbscan import RhoApproxDBSCAN  # noqa: E402
import sota_dpa  # noqa: E402
import sota_lumbermark  # noqa: E402
from datasets import load  # noqa: E402
from kscan import KSCAN  # noqa: E402
from splits import class_table, stratified_parts, stratified_sample  # noqa: E402
import progress  # noqa: E402

warnings.filterwarnings("ignore")
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
OUT_TUNE = RES / "e1_tuning.csv"
OUT_VAL = RES / "e1_validation.csv"
OUT_TEST = RES / "e1_test.csv"
OUT_SPLITS = RES / "e1_splits.csv"
ARCHIVE = RES / "archiwum_podzial_losowy"
PROTOCOL = "stratified-3way-equal-robust"

N_TUNE, N_VAL, N_TEST = 10_000, 10_000, 10_000   # ROWNE rozmiary: eps/min_samples metod
# gestosciowych zaleza od liczby punktow, wiec parametry dobrane na 10 tys. musza byc testowane na 10 tys.
SEEDS = [0, 1, 2, 3, 4]       # powtorzenie r: probka testowa r + ziarno r
TOP_K = 5                     # tyle najlepszych konfiguracji z TUNE trafia do walidacji
VAL_SEEDS = [0, 1, 2]         # metody losowe: srednia z 3 ziaren na walidacji
SPLIT_SEED = 12345
ALL_DATASETS = ["iris1M", "blobs1M", "pendigits", "letter", "shuttle", "mnist", "covtype"]
EPS_Q = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]


# ------------------------------------------------------------------ dane
def get_data(name):
    if name in ("blobs1M", "iris1M"):
        f = "iris_1M_noise.csv" if name == "blobs1M" else "iris_1M_kde.csv"
        df = pd.read_csv(ROOT / "data" / f)
        X = StandardScaler().fit_transform(df.iloc[:, :4].values).astype(np.float32)
        y = df["target"].values.astype(int)
    else:
        X, y = load(name)
        if name == "mnist":
            X = PCA(n_components=50, random_state=0).fit_transform(X).astype(np.float32)
    n = len(X)
    nt = min(N_TUNE, n // 4)
    nv = min(N_VAL, n // 4)
    (t, v), pool = stratified_parts(y, [nt, nv], SPLIT_SEED)
    ns = min(N_TEST, nt, len(pool))     # test tej samej wielkosci co strojenie i walidacja
    tests = [stratified_sample(y, pool, ns, SPLIT_SEED + 100 + r) for r in SEEDS]
    parts = {"tune": t, "val": v, **{f"test{r}": s for r, s in zip(SEEDS, tests)}}
    tab = class_table(name, parts, y)
    return X, y, t, v, tests, tab


def eps_candidates(Z, k, seed=0):
    rng = np.random.default_rng(seed)
    S = Z[rng.choice(len(Z), min(3000, len(Z)), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=min(k + 1, len(S))).fit(S).kneighbors(S)
    return sorted(set(np.round(np.quantile(d[:, -1], EPS_Q), 4).tolist()))


# ---------------------------------------------------------------- siatki
def grids(X, k_true):
    """Zwraca {metoda: (stochastyczna?, [ (opis_parametrow, fabryka(seed)) ])}."""
    n = len(X)
    g = {}
    g["K-Means"] = (True, [({"k": k_true},
                            lambda s: KMeans(k_true, n_init=10, random_state=s))])
    g["MiniBatchKMeans"] = (True, [({"k": k_true},
                                    lambda s: MiniBatchKMeans(k_true, n_init=3, random_state=s))])
    g["GMM"] = (True, [({"k": k_true, "cov": c, "reg_covar": 1e-3},
                        lambda s, c=c: GaussianMixture(k_true, covariance_type=c,
                                                          reg_covar=1e-3, random_state=s))
                       for c in ["full", "diag"]])
    # filtry szumu dla metod centroidowych (to samo zadanie co weryfikacja punktowa K-SCAN)
    g["K-Means+filter"] = (True, [({"k": k_true, "factor": f},
                                   lambda s, f=f: KMeansOutlier(k_true, f, random_state=s))
                                  for f in [1.5, 2.0, 3.0, 4.0]])
    g["GMM+filter"] = (True, [({"k": k_true, "cov": c, "alpha": a, "noise_component": nc},
                               lambda s, c=c, a=a, nc=nc: GMMOutlier(k_true, c, a, nc, random_state=s))
                              for c in ["full", "diag"] for a in [0.001, 0.01, 0.05] for nc in [False, True]])
    g["BIRCH"] = (False, [({"k": k_true, "threshold": t},
                           lambda s, t=t: Birch(n_clusters=k_true, threshold=t))
                          for t in [0.25, 0.5, 1.0, 2.0]])
    db = []
    for ms in [5, 10, 20, 50]:
        for e in eps_candidates(X, ms):
            db.append(({"eps": e, "min_samples": ms},
                       lambda s, e=e, ms=ms: DBSCAN(eps=e, min_samples=ms)))
    g["DBSCAN"] = (False, db)
    g["HDBSCAN"] = (False, [({"min_cluster_size": mcs, "min_samples": ms},
                             lambda s, mcs=mcs, ms=ms: HDBSCAN(min_cluster_size=mcs, min_samples=ms))
                            for mcs in [10, 25, 50, 100, 250] for ms in [None, 5]])
    # OPTICS bez max_eps (ograniczenie psulo wynik, a nie przyspieszalo obliczen)
    opt = [({"min_samples": ms, "xi": xi},
            lambda s, ms=ms, xi=xi: OPTICS(min_samples=ms, xi=xi, n_jobs=1))   # n_jobs=-1 bylo ~13x wolniejsze (watki na kazdy punkt)
           for ms in [10, 25, 50] for xi in [0.01, 0.05]]
    g["OPTICS"] = (False, opt)
    g["Spectral"] = (True, [({"k": k_true, "n_neighbors": nn},
                             lambda s, nn=nn: SpectralClustering(
                                 k_true, affinity="nearest_neighbors", n_neighbors=nn,
                                 assign_labels="cluster_qr", random_state=s, n_jobs=-1))
                            for nn in [10, 30]])
    dpp = []
    for ms in [5, 10, 20, 50]:
        for e in eps_candidates(X, ms):
            for p in [0.1, 0.3]:
                dpp.append(({"eps": e, "min_samples": ms, "p": p},
                            lambda s, e=e, ms=ms, p=p: DBSCANPP(e, ms, p, random_state=s)))
    g["DBSCAN++"] = (True, dpp)
    # rho-approximate DBSCAN (Gan & Tao 2015); rho=0.001 to wartosc domyslna autorow
    rd = []
    for ms in [5, 10, 20, 50]:
        for e in eps_candidates(X, ms):
            for rho in [0.001, 0.1, 0.5]:
                rd.append(({"eps": e, "min_samples": ms, "rho": rho},
                           lambda s, e=e, ms=ms, rho=rho: RhoApproxDBSCAN(e, ms, rho)))
    g["rho-DBSCAN"] = (False, rd)
    # Lumbermark (Gagolewski 2026) - druga metoda SOTA; wymaga k; tylko gdy jest pakiet lumbermark
    if sota_lumbermark.available():
        g["Lumbermark"] = (False, [({"k": k_true, "M": M, "f": f},
                                    lambda s, M=M, f=f: sota_lumbermark.Lumbermark(k_true, M, f))
                                   for M in [1, 5, 10] for f in [0.1, 0.25, 0.5]])
    # DPA (Density Peaks Advanced, Pattern Recognition 2021) - metoda SOTA; tylko gdy jest dadapy
    if sota_dpa.available():
        g["DPA"] = (False, [({"Z": z, "halo": h},
                             lambda s, z=z, h=h: sota_dpa.DPA(Z=z, halo=h))
                            for z in [1.0, 1.65, 2.5, 3.5, 5.0] for h in [False, True]])

    # K-SCAN: eps z k-distance centroidow, MinPts w jednostkach sredniej masy komorki
    # K-SCAN+ = najlepsze parametry K-SCAN + strojone rozszerzenia (weryfikacja punktowa,
    # odzysk brzegow, scalanie malych klastrow) - siatka budowana w main() po K-SCAN
    variants = [("K-SCAN", [{}])]
    for name, exts in variants:
        ks = []
        for k in [500, 1000]:
            k_eff = min(k, n // 5)
            C = MiniBatchKMeans(k_eff, n_init=1, random_state=0).fit(X).cluster_centers_
            mass = n / k_eff
            for mult in [0.5, 1, 2, 4]:
                ms = max(2, int(round(mult * mass)))
                for e in eps_candidates(C, 5):
                    for ext in exts:
                        ks.append(({"k_micro": k_eff, "eps": e, "mass_mult": mult, **ext},
                                   lambda s, k=k_eff, e=e, mult=mult, ext=ext:
                                   ("KSCAN", k, e, mult, ext, s)))
        g[name] = (True, ks)
    g["K-SCAN+"] = (True, None)
    return g


# min_core_weight = 0.5 jest STALY (nie strojony): strojenie na jednym ziarnie nie widzi
# zapadania zaleznego od ziarna (E6, N=10k); kosztuje <= 0.004 ARI na wszystkich zbiorach (E4).
KSCAN_PLUS_EXT = [{"point_outlier_factor": f, "reassign_noise": True, "min_cluster_frac": m,
                   "min_core_weight": 0.5}
                  for f in [1.0, 2.0, 4.0] for m in [None, 0.005, 0.01, 0.02]]


def kscan_plus_grid(ds):
    """Siatka K-SCAN+ wokol najlepszych parametrow K-SCAN dla danego zbioru."""
    import ast
    d = pd.read_csv(OUT_TEST)
    bp = ast.literal_eval(d[(d.dataset == ds) & (d.method == "K-SCAN") & (d.seed == 0)]["params"].iloc[0])
    return [({**bp, **ext}, lambda s, bp=bp, ext=ext:
             ("KSCAN", bp["k_micro"], bp["eps"], bp["mass_mult"], ext, s)) for ext in KSCAN_PLUS_EXT]


def build(factory, seed, n):
    obj = factory(seed)
    if isinstance(obj, tuple) and obj[0] == "KSCAN":
        _, k, e, mult, ext, s = obj
        k = min(k, n // 5)
        return KSCAN(n_micro_clusters=k, eps=e, min_samples=max(2, int(round(mult * n / k))),
                     random_state=s, **ext)
    return obj


# --------------------------------------------------------------- metryki
def labels_of(model, X):
    if hasattr(model, "labels_"):
        return np.asarray(model.labels_)
    return model.predict(X)


def metrics(y, lab):
    clean = y != -1
    out = dict(ARI=adjusted_rand_score(y, lab),
               ARI_clean=adjusted_rand_score(y[clean], lab[clean]),
               NMI=normalized_mutual_info_score(y, lab),
               n_clusters=len(set(lab.tolist()) - {-1}),
               noise_pct=100 * float(np.mean(lab == -1)))
    if (~clean).any():  # zbior ze znanym szumem -> metryki wykrywania szumu dla KAZDEJ metody
        t, p = ~clean, lab == -1
        tp, fp, fn, tn = np.sum(t & p), np.sum(clean & p), np.sum(t & ~p), np.sum(clean & ~p)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.update(noise_precision=pr, noise_recall=rc, noise_FPR=fp / (fp + tn),
                   noise_F1=2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return out


def run_once(factory, seed, X, with_mem):
    m = build(factory, seed, len(X))
    t0 = time.perf_counter()
    m.fit(X)
    t = time.perf_counter() - t0
    lab = labels_of(m, X)
    mem = np.nan
    if with_mem:
        m2 = build(factory, seed, len(X))
        tracemalloc.start()
        m2.fit(X)
        mem = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    return lab, t, mem


def done_keys(path):
    if not path.exists():
        return set()
    d = pd.read_csv(path)
    return set(zip(d["dataset"], d["method"]))


def append(path, rows):
    """Dopisuje wiersze, zachowujac spojny zestaw kolumn (np. gdy pojawia sie 'error')."""
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def archive_old_protocol():
    """Wyniki z innego protokolu przenosimy do archiwum, zeby sie nie mieszaly z nowymi."""
    if not OUT_TEST.exists():
        return
    d = pd.read_csv(OUT_TEST)
    old = d["protocol"].dropna().iloc[0] if "protocol" in d and d["protocol"].notna().any() else "podzial_losowy"
    if old == PROTOCOL:
        return
    arch = RES / f"archiwum_{old}"
    arch.mkdir(exist_ok=True)
    for f in ("e1_tuning.csv", "e1_validation.csv", "e1_test.csv", "e1_summary.csv", "e1_splits.csv", "e1_tune_val_test.csv"):
        if (RES / f).exists():
            (RES / f).replace(arch / f)
    print(f"[archiwum] wyniki E1 z protokolu '{old}' przeniesione do {arch}")


def save_splits(ds, tab):
    old = pd.read_csv(OUT_SPLITS) if OUT_SPLITS.exists() else pd.DataFrame()
    if len(old):
        old = old[old["dataset"] != ds]
    pd.concat([old, tab], ignore_index=True).to_csv(OUT_SPLITS, index=False)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=ALL_DATASETS)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--force", action="store_true",
                    help="usun stare wyniki wybranych metod/zbiorow i policz od nowa")
    args = ap.parse_args()
    archive_old_protocol()
    progress.start(60)
    if args.force:
        for path in (OUT_TUNE, OUT_VAL, OUT_TEST):
            if path.exists():
                d = pd.read_csv(path)
                drop = d["dataset"].isin(args.datasets)
                if args.methods:
                    drop &= d["method"].isin(args.methods)
                d[~drop].to_csv(path, index=False)
    finished = done_keys(OUT_TEST)

    for ds in args.datasets:
        X, y, it, iv, tests, tab = get_data(ds)
        save_splits(ds, tab)
        Xt, yt, Xv, yv = X[it], y[it], X[iv], y[iv]
        k_true = len(set(yt.tolist()) - {-1})
        print(f"\n######## {ds}: TUNE={len(it)} VAL={len(iv)} TEST={len(tests[0])} x{len(tests)} "
              f"d={X.shape[1]} k={k_true} (podzial warstwowy)")
        G = grids(Xt, k_true)
        for meth, (stoch, grid) in G.items():
            if args.methods and meth not in args.methods:
                continue
            if meth == "K-SCAN+":
                grid = kscan_plus_grid(ds)
            if (ds, meth) in finished:
                print(f"  {meth:16s} juz policzone - pomijam")
                continue
            t0 = time.perf_counter()
            # --- strojenie na TUNE (ziarno 0)
            tune_rows = []
            for gi, (params, fac) in enumerate(grid, 1):
                progress.status(f"{ds} / {meth} - strojenie {gi}/{len(grid)}")
                try:
                    lab, t, _ = run_once(fac, 0, Xt, with_mem=False)
                    tune_rows.append(dict(dataset=ds, method=meth, params=str(params),
                                          time_s=t, **metrics(yt, lab)))
                except Exception as e:  # np. brak pamieci
                    tune_rows.append(dict(dataset=ds, method=meth, params=str(params),
                                          error=repr(e)[:200]))
            append(OUT_TUNE, tune_rows)
            ok = [r for r in tune_rows if "ARI" in r]
            if not ok:
                print(f"  {meth:16s} wszystkie konfiguracje nieudane")
                continue
            # --- walidacja: TOP_K najlepszych z TUNE -> wybor na VAL.
            # Metody losowe sprawdzamy na VAL z VAL_SEEDS ziarnami i wybieramy najlepsza SREDNIA
            # (odrzuca to ustawienia, ktore dzialaja tylko dla niektorych ziaren).
            top = sorted(ok, key=lambda r: r["ARI"], reverse=True)[:TOP_K]
            val_rows = []
            for vi, r in enumerate(top, 1):
                progress.status(f"{ds} / {meth} - walidacja {vi}/{len(top)}")
                params, fac = [g for g in grid if str(g[0]) == r["params"]][0]
                aris, ts, last = [], [], None
                try:
                    for vs in (VAL_SEEDS if stoch else [0]):
                        lab, t, _ = run_once(fac, vs, Xv, with_mem=False)
                        last = metrics(yv, lab)
                        aris.append(last["ARI"])
                        ts.append(t)
                    row = dict(dataset=ds, method=meth, params=r["params"], ARI_tune=r["ARI"],
                               time_s=float(np.mean(ts)), **last)
                    row["ARI"] = float(np.mean(aris))
                    row["ARI_val_min"] = float(np.min(aris))
                    row["n_val_seeds"] = len(aris)
                    val_rows.append(row)
                except Exception as e:
                    val_rows.append(dict(dataset=ds, method=meth, params=r["params"],
                                         ARI_tune=r["ARI"], error=repr(e)[:200]))
            vok = [r for r in val_rows if "ARI" in r]
            pick = max(vok, key=lambda r: r["ARI"]) if vok else top[0]
            for r in val_rows:
                r["chosen"] = r is pick
            append(OUT_VAL, val_rows)
            best_params, best_fac = [g for g in grid if str(g[0]) == pick["params"]][0]
            # --- ocena na TEST: 5 powtorzen, kazde na innej probce testowej i z innym ziarnem
            test_rows = []
            for s, its in zip(SEEDS, tests):
                progress.status(f"{ds} / {meth} - test {s + 1}/{len(SEEDS)}")
                Xs, ys = X[its], y[its]
                try:
                    lab, t, mem = run_once(best_fac, s, Xs, with_mem=(s == 0))
                    test_rows.append(dict(dataset=ds, method=meth, seed=s, protocol=PROTOCOL,
                                          params=str(best_params), time_s=t, mem_mib=mem,
                                          **metrics(ys, lab)))
                except Exception as e:
                    test_rows.append(dict(dataset=ds, method=meth, seed=s, protocol=PROTOCOL,
                                          params=str(best_params), error=repr(e)[:200]))
            append(OUT_TEST, test_rows)
            a = [r["ARI"] for r in test_rows if "ARI" in r]
            print(f"  {meth:16s} ARI_tune={top[0]['ARI']:.3f} ARI_val={pick.get('ARI', np.nan):.3f} "
                  f"ARI_test={np.mean(a):.3f}±{np.std(a):.3f}  "
                  f"klastry={test_rows[0].get('n_clusters')}  "
                  f"({len(grid)} konf., {time.perf_counter() - t0:.0f} s)")

    summarize()


def summarize():
    d = pd.read_csv(OUT_TEST)
    if "error" in d:
        d = d[d["error"].isna()]
    s = (d.groupby(["dataset", "method"])
          .agg(ARI=("ARI", "mean"), ARI_std=("ARI", "std"), ARI_clean=("ARI_clean", "mean"),
               NMI=("NMI", "mean"), clusters=("n_clusters", "mean"),
               noise_pct=("noise_pct", "mean"), time_s=("time_s", "mean"),
               mem_mib=("mem_mib", "max"),
               **({"noise_F1": ("noise_F1", "mean")} if "noise_F1" in d else {}))
          .round(3))
    s.to_csv(RES / "e1_summary.csv")
    print("\n========== E1 PODSUMOWANIE (TEST) ==========")
    print(s.to_string())
    piv = s["ARI"].unstack(0)
    print("\nARI: metody x zbiory")
    print(piv.round(3).to_string())
    if OUT_VAL.exists():   # kontrola przeuczenia: ARI na TUNE vs VAL vs TEST dla wybranych parametrow
        v = pd.read_csv(OUT_VAL)
        v = v[v["chosen"] == True]  # noqa: E712
        g = v.set_index(["dataset", "method"])[["ARI_tune", "ARI"]].rename(columns={"ARI": "ARI_val"})
        g = g.join(s["ARI"].rename("ARI_test"))
        g["gap_tune_test"] = g["ARI_tune"] - g["ARI_test"]
        g.round(3).to_csv(RES / "e1_tune_val_test.csv")
        print("\nSrednia roznica ARI (strojenie - test) po metodach:")
        print(g.groupby(level="method")["gap_tune_test"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
