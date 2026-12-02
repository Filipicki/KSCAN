# -*- coding: utf-8 -*-
"""
E9: segmentacja obrazow na BSDS500 - ocena ILOSCIOWA (Rec. 2, Rec. 3 uw. 12, Rec. 4).

Dane: Berkeley Segmentation Dataset 500 (Arbelaez i in., TPAMI 2011): 500 zdjec
481x321, kazde z 4-9 segmentacjami wykonanymi przez ludzi. Pobierane automatycznie
do data/BSDS500 (zrodlo glowne: serwer Berkeley; zapasowe: kopia na GitHubie).

Protokol (te same warunki dla kazdej metody):
  * Cechy piksela: kolor w przestrzeni CIE Lab + polozenie (x, y), wszystkie 5 cech
    standaryzowane w obrebie obrazu (te same cechy dla wszystkich metod).
    -> spojnosc przestrzenna wynika z cech (x, y), co bylo zarzutem Rec. 2.
  * Obraz zmniejszony 2x (241x161 = 38 801 pikseli) - wtedy DBSCAN/HDBSCAN licza sie
    na kazdym obrazie; segmentacje ludzkie skalowane tak samo (najblizszy sasiad).
  * Strojenie parametrow: N_TUNE obrazow ze zbioru VAL, kryterium = sredni PRI.
    Ocena: wszystkie 200 obrazow zbioru TEST (rozlaczny z VAL).
  * Parametry zalezne od obrazu podawane wzglednie (kwantyl odleglosci k-NN), wiec
    ta sama nastawa przenosi sie miedzy obrazami.
  * Piksele oznaczone jako szum (-1) dostaja etykiete najblizszego piksela
    nieszumowego w przestrzeni cech (segmentacja musi pokryc caly obraz).
Metryki (srednia po segmentacjach ludzkich danego obrazu, potem po obrazach):
  PRI  - Probabilistic Rand Index (wyzej = lepiej)
  VoI  - Variation of Information (nizej = lepiej)
  ARI  - Adjusted Rand Index
  F_b  - F-miara granic z tolerancja 0.0075 * przekatna (przyblizenie protokolu BSDS:
         dopasowanie przez transformate odleglosci zamiast dopasowania dwudzielnego)
  + liczba segmentow i czas.
Uzycie:
    python experiments\\e9_bsds500.py            # strojenie + test (wznawialne)
    python experiments\\e9_bsds500.py --slow     # dodatkowo Spectral i OPTICS na 20 obrazach TEST
"""
import io
import os
import sys
import tarfile
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.ndimage import distance_transform_edt
from sklearn.cluster import (DBSCAN, HDBSCAN, OPTICS, Birch, KMeans, MiniBatchKMeans,
                             SpectralClustering)
from sklearn.metrics import adjusted_rand_score, mutual_info_score, rand_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baselines import DBSCANPP, GMMOutlier, KMeansOutlier  # noqa: E402
from kscan import KSCAN  # noqa: E402

warnings.filterwarnings("ignore")
DATA = ROOT / "data" / "BSDS500"
RES = ROOT / "results"
RES.mkdir(exist_ok=True)
OUT_TUNE = RES / "e9_tuning.csv"
OUT_TEST = RES / "e9_test.csv"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
N_TUNE = 10
SCALE = 2
SOURCES = [
    "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz",
    "https://github.com/BIDS/BSDS500/archive/refs/heads/master.zip",
]


# ============================================================ pobieranie
def ensure_data():
    if list(DATA.rglob("groundTruth")):
        return
    DATA.mkdir(parents=True, exist_ok=True)
    for url in SOURCES:
        try:
            print(f"[pobieranie] {url} ...")
            raw = urllib.request.urlopen(url, timeout=120).read()
            if url.endswith(".tgz"):
                tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractall(DATA)
            else:
                zipfile.ZipFile(io.BytesIO(raw)).extractall(DATA)
            if list(DATA.rglob("groundTruth")):
                print("  OK")
                return
        except Exception as e:
            print(f"  nie udalo sie ({e})")
    raise SystemExit("Nie udalo sie pobrac BSDS500. Pobierz recznie BSR_bsds500.tgz i rozpakuj do data/BSDS500.")


def split_files(split):
    img_dir = [p for p in DATA.rglob(f"images/{split}") if p.is_dir()][0]
    gt_dir = [p for p in DATA.rglob(f"groundTruth/{split}") if p.is_dir()][0]
    out = []
    for img in sorted(img_dir.glob("*.jpg")):
        gt = gt_dir / (img.stem + ".mat")
        if gt.exists():
            out.append((img, gt))
    return out


def load_image(img_path, gt_path):
    from PIL import Image
    from skimage.color import rgb2lab
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    im = im.resize((w // SCALE, h // SCALE), Image.Resampling.BILINEAR)
    rgb = np.asarray(im) / 255.0
    lab = rgb2lab(rgb)
    H, W = lab.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    X = np.column_stack([lab.reshape(-1, 3), xx.ravel(), yy.ravel()]).astype(np.float64)
    X = StandardScaler().fit_transform(X).astype(np.float32)
    gts = []
    m = loadmat(gt_path)["groundTruth"]
    for i in range(m.shape[1]):
        seg = m[0, i]["Segmentation"][0, 0]
        gts.append(seg[::SCALE, ::SCALE][:H, :W].astype(np.int32))
    return X, (H, W), gts, rgb


# ============================================================== metryki
def boundaries(seg):
    b = np.zeros(seg.shape, bool)
    b[:, 1:] |= seg[:, 1:] != seg[:, :-1]
    b[1:, :] |= seg[1:, :] != seg[:-1, :]
    return b


def boundary_f(pred, gt, tol):
    bp, bg = boundaries(pred), boundaries(gt)
    if bp.sum() == 0 or bg.sum() == 0:
        return 0.0
    dg = distance_transform_edt(~bg)
    dp = distance_transform_edt(~bp)
    prec = float(np.mean(dg[bp] <= tol))
    rec = float(np.mean(dp[bg] <= tol))
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def entropy(lab):
    _, c = np.unique(lab, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def score(seg, gts):
    s = seg.ravel()
    tol = 0.0075 * np.hypot(*seg.shape)
    pri, voi, ari, fb = [], [], [], []
    for g in gts:
        gv = g.ravel()
        pri.append(rand_score(gv, s))
        voi.append(entropy(s) + entropy(gv) - 2 * mutual_info_score(gv, s))
        ari.append(adjusted_rand_score(gv, s))
        fb.append(boundary_f(seg, g, tol))
    return dict(PRI=np.mean(pri), VoI=np.mean(voi), ARI=np.mean(ari), F_b=np.mean(fb),
                n_segments=len(np.unique(s)))


def fill_noise(X, lab):
    """Piksele-szum -> etykieta najblizszego piksela nieszumowego (w przestrzeni cech)."""
    lab = np.asarray(lab).copy()
    bad = lab == -1
    if bad.any() and (~bad).any():
        knn = KNeighborsClassifier(1).fit(X[~bad], lab[~bad])
        lab[bad] = knn.predict(X[bad])
    elif bad.all():
        lab[:] = 0
    return lab


# ========================================================== metody i siatki
def kdist(X, k, q, rng):
    S = X[rng.choice(len(X), min(3000, len(X)), replace=False)]
    d, _ = NearestNeighbors(n_neighbors=k + 1).fit(S).kneighbors(S)
    return float(np.quantile(d[:, -1], q))


# --jobs N: N obrazow / ustawien liczonych naraz (osobne procesy). Domyslnie 1.
JOBS = next((int(a.split("=")[1]) for a in sys.argv if a.startswith("--jobs=")), 1)
if "--jobs" in sys.argv:
    JOBS = int(sys.argv[sys.argv.index("--jobs") + 1])


def _inner_jobs():
    # przy rownoleglosci po obrazach kazdy proces liczy na 1 rdzeniu (bez przeciazenia CPU)
    return int(os.environ.get("E9_INNER_JOBS", "-1"))


def make(method, p, X, seed=0):
    """Tworzy model dla danego obrazu; parametry wzgledne zamieniane na bezwzgledne."""
    rng = np.random.default_rng(0)
    n = len(X)
    if method == "K-Means":
        return KMeans(p["k"], n_init=4, random_state=seed)
    if method == "MiniBatchKMeans":
        return MiniBatchKMeans(p["k"], n_init=3, random_state=seed)
    if method == "GMM":
        return GaussianMixture(p["k"], covariance_type="full", reg_covar=1e-3, random_state=seed)
    if method == "BIRCH":
        return Birch(n_clusters=p["k"], threshold=p["threshold"])
    if method == "K-Means+filter":
        return KMeansOutlier(p["k"], p["factor"], random_state=seed)
    if method == "GMM+filter":
        return GMMOutlier(p["k"], "full", p["alpha"], True, random_state=seed)
    if method == "DBSCAN":
        return DBSCAN(eps=kdist(X, p["min_samples"], p["q"], rng), min_samples=p["min_samples"])
    if method == "DBSCAN++":
        return DBSCANPP(kdist(X, p["min_samples"], p["q"], rng), p["min_samples"], 0.3, random_state=seed)
    if method == "HDBSCAN":
        return HDBSCAN(min_cluster_size=p["mcs"], min_samples=10)
    if method in ("K-SCAN", "K-SCAN+"):
        k = p["k_micro"]
        C = MiniBatchKMeans(k, n_init=1, random_state=0).fit(X).cluster_centers_
        e = kdist(C, 5, p["q"], rng)
        ext = ({"point_outlier_factor": p["factor"], "reassign_noise": True,
                "min_cluster_frac": p.get("merge")} if method == "K-SCAN+" else {})
        return KSCAN(k, e, max(2, int(round(p["mass_mult"] * n / k))), random_state=seed, **ext)
    if method == "Spectral":
        return SpectralClustering(p["k"], affinity="nearest_neighbors", n_neighbors=10,
                                  assign_labels="cluster_qr", random_state=seed, n_jobs=_inner_jobs())
    if method == "OPTICS":
        return OPTICS(min_samples=p["min_samples"], xi=0.05, n_jobs=_inner_jobs())
    raise ValueError(method)


KS = [4, 8, 12, 16]
GRIDS = {
    "K-Means": [{"k": k} for k in KS],
    "MiniBatchKMeans": [{"k": k} for k in KS],
    "GMM": [{"k": k} for k in KS],
    "BIRCH": [{"k": k, "threshold": t} for k in KS for t in (0.3, 0.6)],
    "K-Means+filter": [{"k": k, "factor": f} for k in KS for f in (2.0, 3.0)],
    "GMM+filter": [{"k": k, "alpha": a} for k in KS for a in (0.001, 0.01)],
    "DBSCAN": [{"min_samples": m, "q": q} for m in (10, 30) for q in (0.5, 0.7, 0.9, 0.97, 0.99)],
    "DBSCAN++": [{"min_samples": m, "q": q} for m in (10, 30) for q in (0.5, 0.7, 0.9, 0.97, 0.99)],
    "HDBSCAN": [{"mcs": c} for c in (100, 300, 1000)],
    "K-SCAN": [{"k_micro": k, "q": q, "mass_mult": mm} for k in (300, 600, 1000)
               for q in (0.1, 0.2, 0.3, 0.5, 0.7) for mm in (0.25, 0.5, 1.0)],
    "K-SCAN+": None,   # = najlepsze parametry K-SCAN + strojony wspolczynnik
}
SLOW = {"Spectral": [{"k": k} for k in KS], "OPTICS": [{"min_samples": m} for m in (30, 100)]}


def segment(method, p, X, shape, seed=0):
    t0 = time.perf_counter()
    m = make(method, p, X, seed)
    m.fit(X)
    lab = np.asarray(m.labels_) if hasattr(m, "labels_") else m.predict(X)
    t = time.perf_counter() - t0
    return fill_noise(X, lab).reshape(shape), t


def _pri(method, p, X, sh, gts):
    return score(segment(method, p, X, sh)[0], gts)["PRI"]


def _test_one(f, todo, best):
    X, sh, gts, _ = load_image(*f)
    rows = []
    for m in todo:
        try:
            seg, t = segment(m, best[m], X, sh)
            rows.append(dict(image=f[0].stem, method=m, params=str(best[m]), time_s=t, **score(seg, gts)))
        except Exception as e:
            rows.append(dict(image=f[0].stem, method=m, params=str(best[m]), error=repr(e)[:200]))
    return rows


def _par(tasks):
    """Uruchamia liste (funkcja, argumenty) - rownolegle, gdy JOBS > 1."""
    if JOBS <= 1:
        return [fn(*a) for fn, a in tasks]
    from joblib import Parallel, delayed
    os.environ["E9_INNER_JOBS"] = "1"
    return Parallel(n_jobs=JOBS, verbose=5)(delayed(fn)(*a) for fn, a in tasks)


# ================================================================= main
def tune(files):
    """Siatka na obrazach VAL; zwraca {metoda: najlepsze parametry}."""
    done = pd.read_csv(OUT_TUNE) if OUT_TUNE.exists() else pd.DataFrame(columns=["method"])
    imgs = [load_image(*f) for f in files]
    best = {}
    for method, grid in GRIDS.items():
        if method == "K-SCAN+":
            bp = best["K-SCAN"]
            grid = [{**bp, "factor": f, "merge": m} for f in (1.0, 4.0)
                    for m in (None, 0.002, 0.005, 0.01, 0.02)]
        if method not in set(done["method"]):
            rows = []
            res = _par([(_pri, (method, p, X, sh, gts)) for p in grid for X, sh, gts, _ in imgs])
            for gi, p in enumerate(grid):
                sc = res[gi * len(imgs):(gi + 1) * len(imgs)]
                rows.append(dict(method=method, params=str(p), PRI=float(np.mean(sc))))
            new = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            new.to_csv(OUT_TUNE, index=False)
            done = new
        d = done[done["method"] == method]
        bp_str = d.loc[d["PRI"].astype(float).idxmax(), "params"]
        best[method] = eval(bp_str)  # noqa: S307 - wlasny, zapisany przez nas slownik
        print(f"  strojenie {method:16s} -> {best[method]}  (PRI={d['PRI'].astype(float).max():.3f})")
    return best


def test(files, best, methods, tag="test"):
    done = set()
    if OUT_TEST.exists():
        d = pd.read_csv(OUT_TEST, dtype={"image": str})
        done = set(zip(d["image"], d["method"]))
    pending = [(f, [m for m in methods if (f[0].stem, m) not in done]) for f in files]
    pending = [(f, t) for f, t in pending if t]
    step = max(1, JOBS)
    for i in range(0, len(pending), step):          # paczka JOBS obrazow naraz, zapis po kazdej
        chunk = pending[i:i + step]
        rows = [r for rs in _par([(_test_one, (f, t, best)) for f, t in chunk]) for r in rs]
        new = pd.DataFrame(rows)
        if OUT_TEST.exists():
            new = pd.concat([pd.read_csv(OUT_TEST, dtype={"image": str}), new], ignore_index=True)
        new.to_csv(OUT_TEST, index=False)
        print(f"  [{tag}] zrobione {min(i + step, len(pending))}/{len(pending)} obrazow")


def figure(files, best):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["K-Means", "GMM", "DBSCAN", "HDBSCAN", "K-SCAN+"]
    pick = files[:3]
    fig, axes = plt.subplots(len(pick), len(show) + 2, figsize=(2.1 * (len(show) + 2), 1.5 * len(pick)))
    for r, f in enumerate(pick):
        X, sh, gts, rgb = load_image(*f)
        axes[r, 0].imshow(rgb)
        axes[r, 1].imshow(boundaries(gts[0]), cmap="gray_r")
        for c, m in enumerate(show):
            seg, _ = segment(m, best[m], X, sh)
            axes[r, c + 2].imshow(rgb * 0.35 + 0.65)
            axes[r, c + 2].imshow(np.ma.masked_where(~boundaries(seg), boundaries(seg)), cmap="autumn")
        for a in axes[r]:
            a.set_xticks([]), a.set_yticks([])
    for c, t in enumerate(["Image", "Human"] + show):
        axes[0, c].set_title(t, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "e9_bsds_examples.png", dpi=300)
    fig.savefig(FIG / "e9_bsds_examples.pdf")


def summary():
    d = pd.read_csv(OUT_TEST, dtype={"image": str})
    if "error" in d:
        d = d[d["error"].isna()]
    d = d.drop_duplicates(["image", "method"], keep="last")   # ochrona przed podwojnym liczeniem
    g = d.groupby("method")
    s = g[["PRI", "VoI", "ARI", "F_b", "n_segments", "time_s"]].mean()
    ci = g["PRI"].agg(lambda v: 1.96 * v.std(ddof=1) / np.sqrt(len(v)))
    s["PRI_ci95"] = ci
    s["n_images"] = g.size()
    s = s.sort_values("PRI", ascending=False).round(3)
    s.to_csv(RES / "e9_summary.csv")
    print("\n===== E9: BSDS500 TEST (srednia po obrazach) =====")
    print("PRI, ARI, F_b: wyzej lepiej; VoI: nizej lepiej")
    print(s.to_string())


def drop_kscan():
    """--redo-kscan: usuwa stare wyniki K-SCAN/K-SCAN+ (nowa siatka i scalanie klastrow)."""
    for path in (OUT_TUNE, OUT_TEST):
        if path.exists():
            d = pd.read_csv(path)
            d[~d["method"].isin(["K-SCAN", "K-SCAN+"])].to_csv(path, index=False)


if __name__ == "__main__":
    if "--redo-kscan" in sys.argv:
        drop_kscan()
    ensure_data()
    val, tst = split_files("val"), split_files("test")
    print(f"BSDS500: VAL={len(val)}, TEST={len(tst)} obrazow; strojenie na {N_TUNE} obrazach VAL")
    best = tune(val[:N_TUNE])
    test(tst, best, list(GRIDS))
    if "--slow" in sys.argv:
        for m, grid in SLOW.items():
            GRIDS[m] = grid
        best_slow = tune(val[:3])
        test(tst[:20], best_slow, list(SLOW), tag="slow")
    figure(tst, best)
    summary()
