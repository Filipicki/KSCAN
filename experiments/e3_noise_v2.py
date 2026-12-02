# -*- coding: utf-8 -*-
"""
E3: wykrywanie szumu (Rec. 2; Rec. 3 uwagi 2 i 8; Rec. 4 - ablacja, ARI vs szum).

Scenariusze (znana prawda o szumie, etykieta -1):
  * 3 klastry gaussowskie, d in {4, 16}
  * rozklad szumu: uniform (prostopadloscian danych), gauss (szeroki, wokol
    srodka danych), student_t (ciezkie ogony, df=2), halo (szum tuz przy
    klastrach - przypadek trudny)
  * poziom szumu: 5%, 20%, 50%
  * dodatkowo dane rzeczywiste: Pendigits + 5% / 20% szumu jednostajnego

Metody z pojeciem szumu: DBSCAN, HDBSCAN, DBSCAN++ oraz warianty K-SCAN (ablacja):
  K-SCAN          - oryginal (szum tylko na poziomie mikro-klastra)
  K-SCAN+point    - + weryfikacja szumu na poziomie punktu
  K-SCAN+reassign - + odzysk punktow brzegowych
  K-SCAN+both     - oba rozszerzenia
Warianty K-SCAN uzywaja TYCH SAMYCH parametrow bazowych (k', eps, MinPts
wybranych dla oryginalu); strojony jest tylko wspolczynnik progu punktowego.

Protokol (wersja 2, 22.11.2026, Rec. 4): kazdy scenariusz dzielimy na TRZY rozlaczne
czesci z zachowaniem proporcji klas i szumu (src/splits.py): STROJENIE (5 tys.) -
przeszukanie siatki, WALIDACJA (5 tys.) - wybor sposrod 3 najlepszych konfiguracji,
TEST (5 tys.) - wynik koncowy, 5 ziaren. Wszystkie czesci rowne, bo eps/min_samples
zaleza od liczby punktow. Liczebnosci: results/e3_splits.csv.
Metryki szumu na TEST: precision, recall, FPR, F1 (+ ARI, ARI_clean).
Wyniki: results/e3_test.csv, results/e3_summary.csv (wznawialne).
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, HDBSCAN, OPTICS, Birch, KMeans, MiniBatchKMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baselines import DBSCANPP, GMMOutlier, KMeansOutlier  # noqa: E402
from datasets import load  # noqa: E402
from kscan import KSCAN  # noqa: E402
from splits import class_table, stratified_parts  # noqa: E402
import progress  # noqa: E402

warnings.filterwarnings("ignore")
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
OUT = RES / "e3_test.csv"
OUT_SPLITS = RES / "e3_splits.csv"
ARCHIVE = RES / "archiwum_podzial_losowy"
PROTOCOL = "stratified-3way-equal-robust"

N_TUNE, N_VAL, N_TEST = 5_000, 5_000, 5_000   # rowne rozmiary (parametry gestosciowe zaleza od N)
TOP_K = 5
VAL_SEEDS = [0, 1, 2]   # srednia z 3 ziaren na walidacji (odporny wybor)
SEEDS = [0, 1, 2, 3, 4]
EPS_Q = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
FACTORS = [1.0, 1.5, 2.0, 3.0, 4.0]
WITH_OPTICS = "--optics" in sys.argv   # OPTICS jest bardzo wolny: osobne uruchomienie
WITH_DPA = "--dpa" in sys.argv         # DPA (SOTA) - osobne srodowisko z dadapy
WITH_LM = "--lumbermark" in sys.argv   # Lumbermark (SOTA 2026)


# ------------------------------------------------------------- scenariusze
def make_noise(X, n, kind, rng):
    lo, hi = X.min(0), X.max(0)
    mu, sd = X.mean(0), X.std(0)
    d = X.shape[1]
    if kind == "uniform":
        return rng.uniform(lo, hi, size=(n, d))
    if kind == "gauss":
        return rng.normal(mu, 1.5 * sd, size=(n, d))
    if kind == "student_t":
        return mu + sd * rng.standard_t(df=2, size=(n, d))
    if kind == "halo":  # punkt klastra + duze przesuniecie -> szum przy klastrach
        base = X[rng.integers(0, len(X), n)]
        return base + rng.normal(0, 3.0, size=(n, d))
    raise ValueError(kind)


def scenario(name, n_total, seed=0):
    """Zwraca X (standaryzowane), y (-1 = szum)."""
    rng = np.random.default_rng(seed)
    if name.startswith("pendigits"):
        lvl = int(name.split("_")[-1]) / 100
        Xc, yc = load("pendigits", scale=False)
        n_noise = int(len(Xc) * lvl / (1 - lvl))
        Xn = make_noise(Xc, n_noise, "uniform", rng)
    else:
        kind, d, lvl = name[len("blobs_"):].rsplit("_", 2)  # np. blobs_student_t_d4_20
        d, lvl = int(d[1:]), int(lvl) / 100
        n_noise = int(n_total * lvl)
        Xc, yc = make_blobs(n_total - n_noise, centers=3, n_features=d,
                            cluster_std=1.0, center_box=(-10, 10), random_state=seed)
        Xn = make_noise(Xc, n_noise, kind, rng)
    X = np.vstack([Xc, Xn])
    y = np.concatenate([yc, -np.ones(len(Xn), dtype=int)])
    idx = rng.permutation(len(X))
    return StandardScaler().fit_transform(X[idx]).astype(np.float32), y[idx]


SCENARIOS = [f"blobs_{k}_d{d}_{l}" for d in (4, 16)
             for k in ("uniform", "gauss", "student_t", "halo")
             for l in (5, 20, 50)] + ["pendigits_5", "pendigits_20"]


# ----------------------------------------------------------------- metryki
def noise_metrics(y, lab):
    t, p = y == -1, lab == -1
    tp, fp = np.sum(t & p), np.sum(~t & p)
    fn, tn = np.sum(t & ~p), np.sum(~t & ~p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    clean = ~t
    return dict(precision=prec, recall=rec,
                FPR=fp / (fp + tn) if fp + tn else 0.0,
                F1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                ARI=adjusted_rand_score(y, lab),
                ARI_clean=adjusted_rand_score(y[clean], lab[clean]),
                n_clusters=len(set(lab.tolist()) - {-1}),
                noise_pct=100 * float(np.mean(p)))


def eps_cands(Z, k):
    rng = np.random.default_rng(0)
    S = Z[rng.choice(len(Z), min(3000, len(Z)), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=min(k + 1, len(S))).fit(S).kneighbors(S)
    return sorted(set(np.round(np.quantile(d[:, -1], EPS_Q), 4).tolist()))


CUR = {"sc": ""}   # biezacy scenariusz (do wskaznika postepu)
VAL = {}   # czesc walidacyjna biezacego scenariusza (ustawiana w main)


def best_of(configs, Xt, yt):
    """configs: lista (params, fabryka(seed)).
    1) ARI na STROJENIU dla calej siatki, 2) TOP_K najlepszych -> ARI na WALIDACJI,
    3) zwraca konfiguracje o najlepszym SREDNIM ARI na walidacji (3 ziarna)."""
    scored = []
    for gi, (params, fac) in enumerate(configs, 1):
        progress.status(f"{CUR['sc']} - strojenie {gi}/{len(configs)}")
        try:
            scored.append((adjusted_rand_score(yt, fac(0).fit(Xt).labels_), params, fac))
        except Exception:
            continue
    if not scored:
        return None
    scored.sort(key=lambda r: r[0], reverse=True)
    top = scored[:TOP_K]
    if "X" not in VAL or len(top) == 1:
        return top[0][1], top[0][2]
    best, best_ari = (top[0][1], top[0][2]), -np.inf
    for vi, (_, params, fac) in enumerate(top, 1):
        progress.status(f"{CUR['sc']} - walidacja {vi}/{len(top)}")
        try:
            a = np.mean([adjusted_rand_score(VAL["y"], fac(vs).fit(VAL["X"]).labels_) for vs in VAL_SEEDS])
        except Exception:
            continue
        if a > best_ari:
            best, best_ari = (params, fac), a
    return best


# ------------------------------------------------------------------ main
def save_splits(sc, tab):
    old = pd.read_csv(OUT_SPLITS) if OUT_SPLITS.exists() else pd.DataFrame()
    if len(old):
        old = old[old["dataset"] != sc]
    pd.concat([old, tab], ignore_index=True).to_csv(OUT_SPLITS, index=False)


def main():
    if OUT.exists():
        d0 = pd.read_csv(OUT)
        old = d0["protocol"].dropna().iloc[0] if "protocol" in d0 and d0["protocol"].notna().any() else "podzial_losowy"
        if old != PROTOCOL:                 # wyniki z innego protokolu -> archiwum
            arch = RES / f"archiwum_{old}"
            arch.mkdir(exist_ok=True)
            for f in ("e3_test.csv", "e3_summary.csv", "e3_splits.csv"):
                if (RES / f).exists():
                    (RES / f).replace(arch / f)
            print(f"[archiwum] wyniki E3 z protokolu '{old}' przeniesione do {arch}")
    if "--force" in sys.argv and OUT.exists():
        OUT.unlink()
    done = set()
    marker = ("OPTICS" if WITH_OPTICS else "DPA" if WITH_DPA else "Lumbermark" if WITH_LM
              else "K-Means+filter")   # wznawianie: scenariusze juz z tym zestawem
    if OUT.exists():
        d = pd.read_csv(OUT)
        done = set(d.loc[d["method"] == marker, "scenario"])
    progress.start(60)
    for sc in SCENARIOS:
        CUR["sc"] = sc
        if sc in done:
            print(f"{sc:28s} juz policzone - pomijam")
            continue
        t0 = time.perf_counter()
        X, y = scenario(sc, N_TUNE + N_VAL + N_TEST)
        tot = N_TUNE + N_VAL + N_TEST
        f = min(1.0, len(X) / tot)
        (it, iv, its), _ = stratified_parts(y, [int(N_TUNE * f), int(N_VAL * f), int(N_TEST * f)], 12345)
        save_splits(sc, class_table(sc, {"tune": it, "val": iv, "test": its}, y))
        Xt, yt = X[it], y[it]
        VAL.update(X=X[iv], y=y[iv])
        Xs, ys = X[its], y[its]
        n = len(Xt)

        methods = {}
        kc = len(set(yt.tolist()) - {-1})          # liczba klas (dla metod wymagajacych k)
        if WITH_LM:       # tryb "tylko Lumbermark": dopisuje Lumbermark do juz policzonych scenariuszy
            import sota_lumbermark
            methods["Lumbermark"] = (False, best_of(
                [({"k": kc, "M": M, "f": f}, lambda s, M=M, f=f, kc=kc: sota_lumbermark.Lumbermark(kc, M, f))
                 for M in (1, 5, 10) for f in (0.1, 0.25, 0.5)], Xt, yt))
        elif WITH_DPA:    # tryb "tylko DPA": dopisuje DPA do juz policzonych scenariuszy
            import sota_dpa
            methods["DPA"] = (False, best_of(
                [({"Z": z, "halo": h}, lambda s, z=z, h=h: sota_dpa.DPA(Z=z, halo=h))
                 for z in (1.0, 1.65, 2.5, 3.5, 5.0) for h in (False, True)], Xt, yt))
        elif WITH_OPTICS:   # tryb "tylko OPTICS": dopisuje OPTICS do juz policzonych scenariuszy
            methods["OPTICS"] = (False, best_of(
                [({"min_samples": m, "xi": 0.05}, lambda s, m=m: OPTICS(min_samples=m, xi=0.05, n_jobs=1))
                 for m in (10, 25, 50)], Xt, yt))
        else:
            # metody bez pojecia szumu (recall szumu = 0 z definicji) - raportowane dla kompletu
            methods["K-Means"] = (True, ({"k": kc}, lambda s, kc=kc: KMeans(kc, n_init=10, random_state=s)))
            methods["GMM"] = (True, best_of(
                [({"k": kc, "cov": c}, lambda s, c=c, kc=kc: GMMOutlier(kc, c, alpha=0.0, random_state=s))
                 for c in ("full", "diag")], Xt, yt))
            methods["BIRCH"] = (False, best_of(
                [({"k": kc, "threshold": t}, lambda s, t=t, kc=kc: Birch(n_clusters=kc, threshold=t))
                 for t in (0.25, 0.5, 1.0, 2.0)], Xt, yt))
            # to samo zadanie co weryfikacja punktowa K-SCAN: filtr szumu dla metod centroidowych
            methods["K-Means+filter"] = (True, best_of(
                [({"k": kc, "factor": f}, lambda s, f=f, kc=kc: KMeansOutlier(kc, f, random_state=s))
                 for f in (1.5, 2.0, 3.0, 4.0)], Xt, yt))
            methods["GMM+filter"] = (True, best_of(
                [({"k": kc, "cov": c, "alpha": a, "noise_component": nc},
                  lambda s, c=c, a=a, nc=nc, kc=kc: GMMOutlier(kc, c, a, nc, random_state=s))
                 for c in ("full", "diag") for a in (0.001, 0.01, 0.05) for nc in (False, True)], Xt, yt))
            methods["DBSCAN"] = (False, best_of(
                [({"eps": e, "min_samples": m}, lambda s, e=e, m=m: DBSCAN(eps=e, min_samples=m))
                 for m in (5, 10, 20, 50) for e in eps_cands(Xt, m)], Xt, yt))
            methods["HDBSCAN"] = (False, best_of(
                [({"min_cluster_size": c, "min_samples": m},
                  lambda s, c=c, m=m: HDBSCAN(min_cluster_size=c, min_samples=m))
                 for c in (10, 25, 50, 100, 250) for m in (None, 5)], Xt, yt))
            methods["DBSCAN++"] = (True, best_of(
                [({"eps": e, "min_samples": m, "p": p},
                  lambda s, e=e, m=m, p=p: DBSCANPP(e, m, p, random_state=s))
                 for m in (5, 10, 20, 50) for e in eps_cands(Xt, m) for p in (0.1, 0.3)], Xt, yt))

            # K-SCAN bazowy
            ks_cfg = []
            for km in (500, 1000):
                km = min(km, n // 5)
                C = MiniBatchKMeans(km, n_init=1, random_state=0).fit(Xt).cluster_centers_
                for mult in (0.5, 1, 2, 4):
                    for e in eps_cands(C, 5):
                        ks_cfg.append(({"k_micro": km, "eps": e, "mass_mult": mult},
                                       lambda s, km=km, e=e, mult=mult:
                                       KSCAN(km, e, max(2, int(round(mult * n / km))), random_state=s)))
            bp, _ = best_of(ks_cfg, Xt, yt)

            def ks_factory(ext, N, bp=bp):
                return lambda s: KSCAN(bp["k_micro"], bp["eps"],
                                       max(2, int(round(bp["mass_mult"] * N / bp["k_micro"]))),
                                       random_state=s, **ext)

            variants = {"K-SCAN": [{}],
                        "K-SCAN+point": [{"point_outlier_factor": f} for f in FACTORS],
                        "K-SCAN+reassign": [{"reassign_noise": True}],
                        "K-SCAN+both": [{"point_outlier_factor": f, "reassign_noise": True}
                                        for f in FACTORS]}
            for vname, exts in variants.items():
                pick = best_of([({**bp, **e}, ks_factory(e, n)) for e in exts], Xt, yt)
                ext = {key: v for key, v in pick[0].items() if key not in bp}
                methods[vname] = (True, (pick[0], ks_factory(ext, len(Xs))))

        # --- TEST
        rows = []
        for mname, (stoch, (params, fac)) in methods.items():
            for s in (SEEDS if stoch else [0]):
                progress.status(f"{sc} - test {mname}, ziarno {s}")
                lab = fac(s).fit(Xs).labels_
                rows.append(dict(scenario=sc, method=mname, seed=s, protocol=PROTOCOL, params=str(params),
                                 **noise_metrics(ys, lab)))
        new = pd.DataFrame(rows)
        if OUT.exists():
            new = pd.concat([pd.read_csv(OUT), new], ignore_index=True)
        new.to_csv(OUT, index=False)
        r = pd.DataFrame(rows).groupby("method")[["F1", "ARI"]].mean()
        print(f"{sc:28s} F1: " + "  ".join(f"{m}={v:.2f}" for m, v in r["F1"].items())
              + f"   ({time.perf_counter() - t0:.0f} s)")
    summarize()


def summarize():
    d = pd.read_csv(OUT)
    s = (d.groupby(["scenario", "method"])
          [["precision", "recall", "FPR", "F1", "ARI", "ARI_clean", "noise_pct"]]
          .agg(["mean", "std"]).round(3))
    s.to_csv(RES / "e3_summary.csv")
    order = [m for m in ["K-SCAN", "K-SCAN+point", "K-SCAN+reassign", "K-SCAN+both",
                         "DBSCAN", "HDBSCAN", "DBSCAN++", "OPTICS", "DPA", "Lumbermark", "K-Means+filter",
                         "GMM+filter", "K-Means", "GMM", "BIRCH"] if m in set(d["method"])]
    for metric in ["F1", "recall", "FPR"]:
        piv = d.groupby(["scenario", "method"])[metric].mean().unstack()[order]
        print(f"\n===== {metric} szumu (TEST, srednia z ziaren) =====")
        print(piv.round(3).to_string())
    print("\nSrednio po wszystkich scenariuszach:")
    print(d.groupby("method")[["precision", "recall", "FPR", "F1", "ARI"]]
           .mean().loc[order].round(3).to_string())


if __name__ == "__main__":
    main()
