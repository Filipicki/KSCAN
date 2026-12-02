# -*- coding: utf-8 -*-
"""
E6: skalowalnosc - czas i pamiec w funkcji N oraz k' (Rec. 2, Rec. 3 uw. 6, Rec. 4).

Czesc A (N): blobs1M (d=4) i covtype (d=54), N od 10 tys. do pelnego zbioru.
   Metody: K-SCAN, DBSCAN, HDBSCAN, DBSCAN++, BIRCH, K-Means, MiniBatchKMeans, GMM.
   Parametry = najlepsze z E1 (results/e1_test.csv). Progi gestosci (MinPts) DBSCAN,
   DBSCAN++ i K-SCAN skalowane proporcjonalnie do N (stala gestosc progowa);
   eps bez zmian. HDBSCAN i pozostale - parametry z E1 bez zmian.
Czesc B (k'): K-SCAN na pelnym blobs1M, k' in {100, 250, 500, 1000, 2500, 5000}.

Kazdy pomiar w OSOBNYM procesie:
   * czas samego fit (bez wczytywania danych),
   * pamiec = szczytowy RSS procesu w trakcie fit minus RSS po wczytaniu danych
     (obejmuje tez alokacje w C/Cythonie - lepsze niz tracemalloc),
   * limit czasu TIMEOUT_S i pamieci MEM_LIMIT_GB; po przekroczeniu metoda nie jest
     uruchamiana dla wiekszych N (zapis 'timeout' / 'memory').
3 powtorzenia (ziarna 0-2). Wyniki dopisywane na biezaco (wznawialne):
   results/e6_scaling.csv, results/e6_kprime.csv
"""
import ast
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
OUT_N = RES / "e6_scaling.csv"
OUT_K = RES / "e6_kprime.csv"

TIMEOUT_S = 600
MEM_LIMIT_GB = 20
REPEATS = [0, 1, 2]
SIZES = {"iris1M": [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000],
         "blobs1M": [10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000],
         "covtype": [10_000, 25_000, 50_000, 100_000, 250_000, 581_012]}
METHODS = ["K-SCAN", "K-SCAN+", "MiniBatchKMeans", "K-Means", "K-Means+filter", "BIRCH", "GMM",
           "GMM+filter", "DBSCAN", "DBSCAN++", "rho-DBSCAN", "HDBSCAN", "Lumbermark"]
KPRIME = [100, 250, 500, 1000, 2500, 5000]
N_REF = 10_000          # rozmiar TUNE w E1 - punkt odniesienia dla skalowania MinPts


# ------------------------------------------------------------------ dane
def get_full(name):
    from sklearn.preprocessing import StandardScaler
    if name in ("blobs1M", "iris1M"):
        f = "iris_1M_noise.csv" if name == "blobs1M" else "iris_1M_kde.csv"
        df = pd.read_csv(ROOT / "data" / f)
        X = df.iloc[:, :4].values
        y = df["target"].values.astype(int)
    else:
        from datasets import load
        X, y = load(name, scale=False)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    rng = np.random.default_rng(12345)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def e1_params(dataset):
    """Najlepsze parametry z E1 (kolumna params, seed 0)."""
    p = RES / "e1_test.csv"
    out = {}
    if p.exists():
        d = pd.read_csv(p)
        d = d[(d["dataset"] == dataset) & (d["seed"] == 0)]
        for _, r in d.iterrows():
            out[r["method"]] = ast.literal_eval(r["params"])
    return out


def build(method, params, N, seed, k_true):
    from sklearn.cluster import DBSCAN, HDBSCAN, Birch, KMeans, MiniBatchKMeans
    from sklearn.mixture import GaussianMixture
    from baselines import DBSCANPP, GMMOutlier, KMeansOutlier
    from kscan import KSCAN
    from rho_dbscan import RhoApproxDBSCAN
    scale = N / N_REF
    if method in ("K-SCAN", "K-SCAN+"):
        k = params.get("k_micro", 1000)
        ext = {key: v for key, v in params.items() if key not in ("k_micro", "eps", "mass_mult")}
        return KSCAN(n_micro_clusters=k, eps=params["eps"],
                     min_samples=max(2, int(round(params["mass_mult"] * N / k))),
                     random_state=seed, **ext)
    if method == "DBSCAN":
        return DBSCAN(eps=params["eps"], min_samples=max(2, int(round(params["min_samples"] * scale))))
    if method == "Lumbermark":
        from sota_lumbermark import Lumbermark
        return Lumbermark(k_true, params.get("M", 5), params.get("f", 0.25))
    if method == "rho-DBSCAN":
        return RhoApproxDBSCAN(params["eps"], max(2, int(round(params["min_samples"] * scale))),
                               params["rho"])
    if method == "DBSCAN++":
        return DBSCANPP(params["eps"], max(2, int(round(params["min_samples"] * scale))),
                        params["p"], random_state=seed)
    if method == "HDBSCAN":
        return HDBSCAN(min_cluster_size=params["min_cluster_size"],
                       min_samples=params["min_samples"])
    if method == "BIRCH":
        return Birch(n_clusters=k_true, threshold=params.get("threshold", 0.5))
    if method == "K-Means":
        return KMeans(k_true, n_init=10, random_state=seed)
    if method == "MiniBatchKMeans":
        return MiniBatchKMeans(k_true, n_init=3, random_state=seed)
    if method == "K-Means+filter":
        return KMeansOutlier(k_true, params["factor"], random_state=seed)
    if method == "GMM+filter":
        return GMMOutlier(k_true, params["cov"], params["alpha"], params["noise_component"],
                          random_state=seed)
    if method == "GMM":
        return GaussianMixture(k_true, covariance_type=params.get("cov", "full"),
                               reg_covar=1e-3, random_state=seed)
    raise ValueError(method)


# --------------------------------------------------------- proces potomny
def worker(q, dataset, N, method, params, seed, k_true):
    warnings.filterwarnings("ignore")
    from sklearn.metrics import adjusted_rand_score
    X, y = get_full(dataset)
    X, y = X[:N], y[:N]
    model = build(method, params, N, seed, k_true)
    q.put(("ready", psutil.Process().memory_info().rss))
    t0 = time.perf_counter()
    model.fit(X)
    t = time.perf_counter() - t0
    lab = np.asarray(model.labels_) if hasattr(model, "labels_") else model.predict(X)
    q.put(("done", t, adjusted_rand_score(y, lab), len(set(lab.tolist()) - {-1}),
           100 * float(np.mean(lab == -1))))


def measure(dataset, N, method, params, seed, k_true):
    q = mp.Queue()
    p = mp.Process(target=worker, args=(q, dataset, N, method, params, seed, k_true))
    p.start()
    proc = psutil.Process(p.pid)
    base, peak, t_start, status, res = None, 0, None, "ok", None
    while True:
        try:
            msg = q.get(timeout=0.05)
            if msg[0] == "ready":
                base, t_start = msg[1], time.time()
            else:
                res = msg
                break
        except Exception:
            pass
        if not p.is_alive():
            status = "crash"
            break
        try:
            rss = proc.memory_info().rss
        except psutil.Error:
            rss = 0
        if base is not None:
            peak = max(peak, rss)
            if time.time() - t_start > TIMEOUT_S:
                status = "timeout"
                break
            if rss > MEM_LIMIT_GB * 2**30:
                status = "memory"
                break
    if p.is_alive():
        p.terminate()
    p.join()
    row = dict(dataset=dataset, N=N, method=method, seed=seed, status=status,
               params=str(params))
    if res:
        row.update(time_s=res[1], ARI=res[2], n_clusters=res[3], noise_pct=res[4],
                   mem_mib=(peak - base) / 2**20 if base else np.nan)
    return row


def append(path, row):
    new = pd.DataFrame([row])
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


# ------------------------------------------------------------------ main
def part_a():
    done = set()
    if OUT_N.exists():
        d = pd.read_csv(OUT_N)
        done = set(zip(d.dataset, d.N, d.method, d.seed))
    for ds, sizes in SIZES.items():
        P = e1_params(ds)
        k_true = 7 if ds == "covtype" else 3
        for method in METHODS:
            if method not in P:
                print(f"[{ds}] brak parametrow z E1 dla {method} - pomijam")
                continue
            failed = False
            reps = [0] if method in ("DBSCAN", "HDBSCAN", "BIRCH", "rho-DBSCAN") else REPEATS
            if method == "Lumbermark":
                reps = REPEATS   # deterministyczny, ale 3 powtorzenia daja rozrzut czasu
            for N in sizes:
                for s in reps:
                    if (ds, N, method, s) in done:
                        continue
                    if failed:
                        break
                    row = measure(ds, N, method, P[method], s, k_true)
                    append(OUT_N, row)
                    print(f"[{ds}] {method:16s} N={N:>9,d} seed={s}  {row['status']:8s}"
                          f"  t={row.get('time_s', np.nan):8.2f}s"
                          f"  mem={row.get('mem_mib', np.nan):9.1f} MiB"
                          f"  ARI={row.get('ARI', np.nan):.3f}")
                    if row["status"] != "ok":
                        failed = True


def part_b():
    done = set()
    if OUT_K.exists():
        d = pd.read_csv(OUT_K)
        done = set(zip(d.k_micro, d.seed))
    P = e1_params("blobs1M").get("K-SCAN")
    if P is None:
        print("brak parametrow K-SCAN z E1 dla blobs1M - pomijam czesc B")
        return
    N = SIZES["blobs1M"][-1]
    for k in KPRIME:
        for s in REPEATS:
            if (k, s) in done:
                continue
            row = measure("blobs1M", N, "K-SCAN", {**P, "k_micro": k}, s, 3)
            row["k_micro"] = k
            append(OUT_K, row)
            print(f"[k'] k'={k:>5d} seed={s}  {row['status']:8s}  t={row.get('time_s', np.nan):7.2f}s"
                  f"  mem={row.get('mem_mib', np.nan):8.1f} MiB  ARI={row.get('ARI', np.nan):.4f}"
                  f"  klastry={row.get('n_clusters')}")


def summarize():
    if OUT_N.exists():
        d = pd.read_csv(OUT_N)
        ok = d[d.status == "ok"]
        t = ok.groupby(["dataset", "method", "N"])["time_s"].mean().unstack("N").round(2)
        m = ok.groupby(["dataset", "method", "N"])["mem_mib"].max().unstack("N").round(0)
        fails = d[d.status != "ok"].groupby(["dataset", "method"])["N"].min()
        print("\n===== CZAS [s] (srednia) =====\n" + t.to_string())
        print("\n===== PAMIEC [MiB] (szczyt) =====\n" + m.to_string())
        if len(fails):
            print("\n===== Pierwsze N, przy ktorym metoda nie zmiescila sie w limicie =====")
            print(d[d.status != "ok"].groupby(["dataset", "method"])[["N", "status"]].first().to_string())
    if OUT_K.exists():
        k = pd.read_csv(OUT_K)
        k = k[k.status == "ok"].groupby("k_micro")[["time_s", "mem_mib", "ARI", "n_clusters"]]
        print("\n===== K-SCAN vs k' (N = 1 mln) =====")
        print(k.agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    mp.freeze_support()
    # np.  python experiments\\e6_scalability.py --methods K-SCAN+ --datasets iris1M --force
    def _arg(name):
        if name not in sys.argv:
            return None
        i = sys.argv.index(name) + 1
        out = []
        while i < len(sys.argv) and not sys.argv[i].startswith("--"):
            out.append(sys.argv[i])
            i += 1
        return out
    ONLY_M, ONLY_D = _arg("--methods"), _arg("--datasets")
    if ONLY_M:
        METHODS[:] = [m for m in METHODS if m in ONLY_M]
    if ONLY_D:
        for k in list(SIZES):
            if k not in ONLY_D:
                del SIZES[k]
    if "--force" in sys.argv and OUT_N.exists():
        d = pd.read_csv(OUT_N)
        d[~(d.method.isin(METHODS) & d.dataset.isin(list(SIZES)))].to_csv(OUT_N, index=False)
    part_a()
    if not (ONLY_M or ONLY_D):
        part_b()
    summarize()
