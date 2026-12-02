# -*- coding: utf-8 -*-
"""
Wspolny protokol strojenie -> walidacja -> test (ten sam co w E1 i E3).

* TUNE: cala siatka parametrow, ziarno 0, kryterium ARI.
* VAL : 5 najlepszych konfiguracji z TUNE; metody losowe - srednie ARI z ziaren 0, 1, 2
        (odporny wybor), metody deterministyczne - jedno uruchomienie.
* TEST: 5 powtorzen; powtorzenie r = inna warstwowa probka testowa r + ziarno r.
Wszystkie trzy czesci sa rozlaczne, rownej wielkosci i z tymi samymi proporcjami klas
(takze szumu) - src/splits.py.

Fabryka modelu ma postac  fac(seed, N) -> estymator  (N = liczba punktow, na ktorych model
bedzie uczony; potrzebne, bo MinPts K-SCAN jest liczone w jednostkach sredniej masy komorki).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from splits import class_table, stratified_parts, stratified_sample
import progress

PROTOCOL = "stratified-3way-equal-robust"
SEEDS = [0, 1, 2, 3, 4]
TOP_K = 5
VAL_SEEDS = [0, 1, 2]
SPLIT_SEED = 12345


def make_splits(y, n_part, name="", seed=SPLIT_SEED):
    """Trzy rozlaczne czesci rownej wielkosci min(n_part, N/4), warstwowo wg klas.
    Zwraca (tune_idx, val_idx, [test_idx x5], tabela_liczebnosci)."""
    n = len(y)
    nt = min(n_part, n // 4)
    (t, v), pool = stratified_parts(y, [nt, nt], seed)
    ns = min(nt, len(pool))
    tests = [stratified_sample(y, pool, ns, seed + 100 + r) for r in SEEDS]
    tab = class_table(name, {"tune": t, "val": v, **{f"test{r}": s for r, s in zip(SEEDS, tests)}}, y)
    return t, v, tests, tab


def metrics(y, lab):
    clean = y != -1
    out = dict(ARI=adjusted_rand_score(y, lab),
               ARI_clean=adjusted_rand_score(y[clean], lab[clean]) if clean.any() else np.nan,
               NMI=normalized_mutual_info_score(y, lab),
               n_clusters=len(set(lab.tolist()) - {-1}),
               noise_pct=100 * float(np.mean(lab == -1)))
    if (~clean).any():
        t, p = ~clean, lab == -1
        tp, fp, fn, tn = np.sum(t & p), np.sum(clean & p), np.sum(t & ~p), np.sum(clean & ~p)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.update(noise_precision=pr, noise_recall=rc, noise_FPR=fp / (fp + tn),
                   noise_F1=2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return out


def fit_labels(fac, seed, X):
    m = fac(seed, len(X))
    t0 = time.perf_counter()
    m.fit(X)
    t = time.perf_counter() - t0
    lab = np.asarray(m.labels_) if hasattr(m, "labels_") else m.predict(X)
    return lab, t


def select_and_test(grid, stoch, X, y, it, iv, tests, label=""):
    """grid = [(params_dict, fac(seed, N))]. Zwraca (tune_rows, val_rows, test_rows, best_params).
    Wiersze nie maja kolumn identyfikujacych (zbior, metoda) - dopisuje je wywolujacy."""
    Xt, yt, Xv, yv = X[it], y[it], X[iv], y[iv]
    tune = []
    for gi, (p, fac) in enumerate(grid, 1):
        progress.status(f"{label} - strojenie {gi}/{len(grid)}")
        try:
            lab, t = fit_labels(fac, 0, Xt)
            tune.append(dict(params=str(p), time_s=t, **metrics(yt, lab)))
        except Exception as e:  # noqa: BLE001
            tune.append(dict(params=str(p), error=repr(e)[:200]))
    ok = [r for r in tune if "ARI" in r]
    if not ok:
        return tune, [], [], None
    top = sorted(ok, key=lambda r: r["ARI"], reverse=True)[:TOP_K]
    by_str = {str(p): (p, f) for p, f in grid}
    val = []
    for vi, r in enumerate(top, 1):
        progress.status(f"{label} - walidacja {vi}/{len(top)}")
        p, fac = by_str[r["params"]]
        aris, last = [], None
        try:
            for vs in (VAL_SEEDS if stoch else [0]):
                lab, _ = fit_labels(fac, vs, Xv)
                last = metrics(yv, lab)
                aris.append(last["ARI"])
            row = dict(params=r["params"], ARI_tune=r["ARI"], **last)
            row.update(ARI=float(np.mean(aris)), ARI_val_min=float(np.min(aris)), n_val_seeds=len(aris))
            val.append(row)
        except Exception as e:  # noqa: BLE001
            val.append(dict(params=r["params"], ARI_tune=r["ARI"], error=repr(e)[:200]))
    vok = [r for r in val if "ARI" in r]
    pick = max(vok, key=lambda r: r["ARI"]) if vok else dict(params=top[0]["params"])
    for r in val:
        r["chosen"] = r["params"] == pick["params"]
    best_p, best_f = by_str[pick["params"]]
    test = []
    for s, its in zip(SEEDS, tests):
        progress.status(f"{label} - test {s + 1}/{len(SEEDS)}")
        try:
            lab, t = fit_labels(best_f, s, X[its])
            test.append(dict(seed=s, protocol=PROTOCOL, params=str(best_p), time_s=t,
                             ARI_tune=next(r["ARI"] for r in ok if r["params"] == pick["params"]),
                             ARI_val=pick.get("ARI", np.nan), **metrics(y[its], lab)))
        except Exception as e:  # noqa: BLE001
            test.append(dict(seed=s, protocol=PROTOCOL, params=str(best_p), error=repr(e)[:200]))
    return tune, val, test, best_p


def append(path, rows):
    if not rows:
        return
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)


def archive_if_old(res_dir, files):
    """Pliki wynikow bez kolumny protocol (lub z innym protokolem) -> results/archiwum_<stary>/."""
    first = res_dir / files[0]
    if not first.exists():
        return
    d = pd.read_csv(first, nrows=50)
    old = (d["protocol"].dropna().iloc[0] if "protocol" in d and d["protocol"].notna().any()
           else "podzial_losowy")
    if old == PROTOCOL:
        return
    arch = res_dir / f"archiwum_{old}"
    arch.mkdir(exist_ok=True)
    for f in files:
        if (res_dir / f).exists():
            (res_dir / f).replace(arch / f)
    print(f"[archiwum] {', '.join(files)} z protokolu '{old}' przeniesione do {arch}")
