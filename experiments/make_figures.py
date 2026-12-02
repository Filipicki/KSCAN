# -*- coding: utf-8 -*-
"""
Rysunki (300 dpi, PNG + PDF) i tabele statystyczne do artykulu z plikow results/*.csv.
Uzycie:  python experiments\\make_figures.py      -> results/figures/, results/tables/
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
FIG = RES / "figures"
TAB = RES / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

# Stale kolory metod (kolor nalezy do metody, nie do pozycji) - paleta zwalidowana pod CVD
C = {"K-SCAN": "#2a78d6", "K-SCAN+": "#2a78d6", "K-SCAN+both": "#2a78d6",
     "DBSCAN": "#eb6834", "HDBSCAN": "#1baf7a", "DBSCAN++": "#eda100",
     "K-Means": "#e87ba4", "GMM": "#008300", "BIRCH": "#6250d6", "Spectral": "#e34948",
     "MiniBatchKMeans": "#8a8985", "OPTICS": "#52514e",
     "K-Means+filter": "#e87ba4", "GMM+filter": "#008300", "rho-DBSCAN": "#eb6834", "DPA": "#0b0b0b", "Lumbermark": "#9a6700"}
LS = {"K-SCAN+": "--", "K-SCAN+both": "--", "K-Means+filter": "--", "GMM+filter": "--",
      "rho-DBSCAN": ":"}
MK = {"K-SCAN": "o", "K-SCAN+": "o", "K-SCAN+both": "o", "DBSCAN": "s", "HDBSCAN": "^",
      "DBSCAN++": "D", "K-Means": "v", "GMM": "P", "BIRCH": "X", "Spectral": "*",
      "MiniBatchKMeans": "h", "OPTICS": "<", "K-Means+filter": "v", "GMM+filter": "P", "rho-DBSCAN": "s", "DPA": "d", "Lumbermark": "p"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8985", "axes.labelcolor": "#0b0b0b",
                     "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
                     "savefig.dpi": 300, "figure.dpi": 100})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  zapisano", name)


def line(ax, x, y, m, label=None, **kw):
    ax.plot(x, y, color=C.get(m, "#8a8985"), ls=LS.get(m, "-"), marker=MK.get(m, "o"),
            markeredgecolor="white", markeredgewidth=0.8, label=label or m, **kw)


def ci95(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


# ===================================================================== E1
def e1():
    p = RES / "e1_test.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    if "error" in d:
        d = d[d["error"].isna()]
    g = d.groupby(["method", "dataset"])["ARI"]
    tab = pd.DataFrame({"mean": g.mean(), "std": g.std(), "ci95": g.apply(ci95)}).reset_index()
    tab.to_csv(TAB / "e1_ari_mean_std_ci.csv", index=False)
    piv = tab.pivot(index="method", columns="dataset", values="mean")
    full = piv.dropna()
    # Friedman + srednie rangi (wyzsza ARI = lepsza = ranga 1)
    ranks = full.rank(ascending=False, axis=0).mean(axis=1).sort_values()
    fr = stats.friedmanchisquare(*[full.loc[m].values for m in full.index])
    k, n = len(full), full.shape[1]
    q = {5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313, 14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489,
         19: 3.517, 20: 3.544}
    cd = q.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * n))
    with open(TAB / "e1_friedman.txt", "w", encoding="utf8") as f:
        f.write(f"Friedman chi2={fr.statistic:.3f}, p={fr.pvalue:.4g}, metody={k}, zbiory={n}\n")
        f.write(f"Nemenyi CD (alpha=0.05) = {cd:.3f}\n\nSrednie rangi (ARI):\n")
        f.write(ranks.round(2).to_string())
    print(f"  Friedman p={fr.pvalue:.4g}, CD={cd:.2f}; rangi:\n" + ranks.round(2).to_string())
    # tabela LaTeX: srednia ± std
    order = ["blobs1M", "pendigits", "shuttle", "letter", "mnist", "covtype"]
    cols = [c for c in order if c in piv.columns]
    sd = tab.pivot(index="method", columns="dataset", values="std")
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Method & " + " & ".join(cols) + r" \\", r"\midrule"]
    for m in ranks.index.tolist() + [x for x in piv.index if x not in ranks.index]:
        cells = []
        for c in cols:
            v, s = piv.loc[m, c], sd.loc[m, c]
            best = v == piv[c].max()
            txt = "--" if pd.isna(v) else (f"{v:.3f}" + (f" $\\pm$ {s:.3f}" if pd.notna(s) and s > 0 else ""))
            cells.append(f"\\textbf{{{txt}}}" if best else txt)
        lines.append(m + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "e1_ari_table.tex").write_text("\n".join(lines), encoding="utf8")

    # rysunek: srednie rangi (krotsza = lepsza)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ys = np.arange(len(ranks))
    ax.barh(ys, ranks.values, color=[C.get(m, "#8a8985") for m in ranks.index], height=0.6)
    ax.set_yticks(ys, ranks.index)
    ax.invert_yaxis()
    ax.set_xlabel("Average rank by ARI across datasets (lower is better)")
    ax.grid(axis="y", visible=False)
    for y_, v in zip(ys, ranks.values):
        ax.text(v + 0.08, y_, f"{v:.2f}", va="center", color="#52514e", fontsize=8)
    ax.set_title(f"Friedman test p = {fr.pvalue:.3g}; Nemenyi CD = {cd:.2f}", fontsize=9, color="#52514e")
    save(fig, "e1_average_ranks")


# ===================================================================== E3
def e3():
    p = RES / "e3_test.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    d["family"] = d["scenario"].str.replace(r"^blobs_", "", regex=True).str.replace(
        r"_d\d+_\d+$", "", regex=True).str.replace(r"_\d+$", "", regex=True)
    meths = ["K-SCAN", "K-SCAN+both", "DBSCAN", "HDBSCAN", "DBSCAN++"]
    fams = ["uniform", "gauss", "student_t", "halo", "pendigits"]
    m = d[d.method.isin(meths)].groupby(["family", "method"])["F1"].mean().unstack()[meths].loc[fams]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    w = 0.16
    x = np.arange(len(fams))
    for i, mt in enumerate(meths):
        ax.bar(x + (i - 2) * w, m[mt].values, w * 0.88, color=C[mt],
               hatch="///" if mt == "K-SCAN+both" else None, edgecolor="white", linewidth=0.5,
               label="K-SCAN + point check + reassign" if mt == "K-SCAN+both" else mt)
    ax.set_xticks(x, ["Uniform", "Gaussian", "Student-t", "Halo", "Pendigits\n(real)"])
    ax.set_ylabel("Noise-detection F1")
    ax.set_ylim(0, 1.05)
    ax.legend(ncol=3, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, "e3_noise_f1_by_distribution")
    # ablacja: tabela
    ab = d.groupby("method")[["precision", "recall", "FPR", "F1", "ARI"]].agg(["mean", ci95]).round(3)
    ab.to_csv(TAB / "e3_ablation.csv")


# ===================================================================== E6
def e6():
    p = RES / "e6_scaling.csv"
    if p.exists():
        d = pd.read_csv(p)
        ok = d[d.status == "ok"]
        meths = ["K-SCAN", "K-SCAN+", "DBSCAN", "DBSCAN++", "HDBSCAN", "BIRCH", "GMM", "K-Means",
                 "GMM+filter", "K-Means+filter", "rho-DBSCAN", "Lumbermark"]
        meths = [m for m in meths if m in C]
        for ds, title in [("iris1M", "Iris-1M, KDE (d = 4)"), ("blobs1M", "Blobs-1M (d = 4)"), ("covtype", "Covertype (d = 54)")]:
            fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
            for ax, col, lab in [(axes[0], "time_s", "Fit time [s]"), (axes[1], "mem_mib", "Peak memory [MiB]")]:
                for mt in meths:
                    s = ok[(ok.dataset == ds) & (ok.method == mt)]
                    if s.empty:
                        continue
                    agg = s.groupby("N")[col].agg(["mean", "std"])
                    line(ax, agg.index, agg["mean"].clip(lower=0.1), mt, lw=1.6)
                    if col == "time_s" and (agg["std"].fillna(0) > 0).any():
                        ax.fill_between(agg.index, (agg["mean"] - agg["std"]).clip(lower=0.1),
                                        agg["mean"] + agg["std"], color=C[mt], alpha=0.12, lw=0)
                    f = d[(d.dataset == ds) & (d.method == mt) & (d.status != "ok")]
                    if len(f) and col == "time_s":
                        ax.plot(f.N.min(), 600, marker="x", color=C[mt], ms=8, mew=2, ls="none")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel("Number of observations N")
                ax.set_ylabel(lab)
            axes[0].axhline(600, color="#8a8985", lw=0.8, ls=":")
            axes[0].text(axes[0].get_xlim()[0] * 1.1, 700, "time limit (×: run aborted)", fontsize=7,
                         color="#52514e")
            axes[1].axhline(20 * 1024, color="#8a8985", lw=0.8, ls=":")
            h, l_ = axes[0].get_legend_handles_labels()
            axes[0].set_title(title, fontsize=9, loc="left")
            fig.legend(h, l_, ncol=5, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
            save(fig, f"e6_scaling_{ds}")
    p = RES / "e6_kprime.csv"
    if p.exists():
        k = pd.read_csv(p)
        k = k[k.status == "ok"].groupby("k_micro")
        fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
        a = k["time_s"].agg(["mean", "std"])
        axes[0].errorbar(a.index, a["mean"], yerr=a["std"], color=C["K-SCAN"], marker="o",
                         capsize=3, mec="white")
        axes[0].set_xscale("log")
        axes[0].set_xlabel("Number of micro-clusters k′")
        axes[0].set_ylabel("Fit time [s]  (N = 10⁶)")
        b = k["ARI"].agg(["mean", "std"])
        axes[1].errorbar(b.index, b["mean"], yerr=b["std"], color=C["K-SCAN"], marker="o",
                         capsize=3, mec="white")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Number of micro-clusters k′")
        axes[1].set_ylabel("ARI  (N = 10⁶)")
        save(fig, "e6_kprime")


# ===================================================================== E5
def e5():
    p = RES / "e5_sensitivity.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    e = d[d.param == "eps_mult"]
    dss = ["blobs1M", "pendigits", "shuttle", "letter", "mnist", "covtype"]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=True)
    for ax, ds in zip(axes.flat, dss):
        for mt in ["K-SCAN", "DBSCAN"]:
            s = e[(e.dataset == ds) & (e.method == mt)].groupby("value")["ARI"].mean()
            line(ax, s.index, s.values, mt, lw=1.6, ms=4)
        ax.axvline(1.0, color="#8a8985", lw=0.8, ls=":")
        ax.set_title(ds, fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("ε relative to tuned value")
    for ax in axes[:, 0]:
        ax.set_ylabel("ARI")
    h, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "e5_eps_sensitivity")
    DS_COL = dict(zip(dss, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ds in dss:
        s = d[(d.param == "mass_mult") & (d.dataset == ds)].groupby("value")["ARI"].mean()
        axes[0].plot(s.index, s.values, marker="o", lw=1.4, ms=4, label=ds, color=DS_COL[ds])
        s = d[(d.param == "k_micro") & (d.dataset == ds)].groupby("value")["ARI"].mean()
        axes[1].plot(s.index, s.values, marker="o", lw=1.4, ms=4, label=ds, color=DS_COL[ds])
    for ax in axes:
        ax.set_xscale("log")
        ax.set_ylabel("ARI")
    axes[0].set_xlabel("MinPts / mean micro-cluster mass")
    axes[1].set_xlabel("Number of micro-clusters k′")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, "e5_minpts_kprime")


# ===================================================================== E7
def e7():
    p = RES / "e7_dimensionality.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    b = d[d.scenario.str.startswith("blobs")]
    mn = d[d.scenario.str.startswith("mnist")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for mt in ["K-SCAN", "K-SCAN+", "DBSCAN", "HDBSCAN", "DBSCAN++"]:
        s = b[b.method == mt].groupby("d")["noise_F1"].mean()
        line(axes[0], s.index, s.values, mt,
             label="K-SCAN + point check" if mt == "K-SCAN+" else mt, lw=1.6, ms=4)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Dimensionality d (synthetic, 5% noise)")
    axes[0].set_ylabel("Noise-detection F1")
    axes[0].legend(fontsize=7)
    for mt in ["K-SCAN", "K-Means", "GMM", "BIRCH", "DBSCAN", "HDBSCAN"]:
        s = mn[mn.method == mt].groupby("d")["ARI"].mean()
        line(axes[1], s.index, s.values, mt, lw=1.6, ms=4)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("PCA dimensionality d (MNIST)")
    axes[1].set_ylabel("ARI")
    axes[1].legend(fontsize=7)
    save(fig, "e7_dimensionality")
    conc = d.groupby("scenario")[["d", "rel_contrast", "nn_to_mean"]].first()
    conc.to_csv(TAB / "e7_distance_concentration.csv")


# ===================================================================== E8
def e8():
    p = RES / "e8_heterogeneous.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    ov = d[d.scenario.str.startswith("overlap")].copy()
    ov["sep"] = ov.scenario.str.extract(r"sep(\d)").astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, dim in zip(axes, (2, 10)):
        for mt in ["K-SCAN+", "DBSCAN", "HDBSCAN", "K-Means", "GMM", "Spectral"]:
            s = ov[(ov.d == dim) & (ov.method == mt)].groupby("sep")["ARI"].mean()
            line(ax, s.index, s.values, mt, lw=1.6, ms=4)
        ax.set_xlabel("Centre separation [cluster σ]")
        ax.set_title(f"d = {dim}", fontsize=9)
    axes[0].set_ylabel("ARI")
    h, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=6, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "e8_overlap")
    t = d.groupby(["scenario", "method"])["ARI"].mean().unstack().round(3)
    t.to_csv(TAB / "e8_ari.csv")


if __name__ == "__main__":
    for f in (e1, e3, e5, e6, e7, e8):
        print(f.__name__)
        f()
