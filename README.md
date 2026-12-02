# K-SCAN: hybrid clustering with Mini-Batch K-Means and weighted DBSCAN

Code, results and figures for the article:

> F. Kosiorowski, G. Sroka, *K-SCAN clustering algorithm* (Rzeszów University of Technology), under revision in *Big Data Research*.

K-SCAN compresses the data with Mini-Batch K-Means into `k'` weighted centroids (weight = number of points in the cell),
runs a weighted DBSCAN on the centroids (a centroid is a core point when the total weight in its ε-neighbourhood
is at least `MinPts`) and propagates the labels back to the points. The K-SCAN+ variant additionally
checks noise for every single point, recovers border points, guards against merging clusters through light
centroids lying in noise and merges very small clusters.

The only implementation of the algorithm is [`src/kscan.py`](src/kscan.py); all experiments import it from there.

```python
from kscan import KSCAN
model = KSCAN(n_micro_clusters=1000, eps=0.3, min_samples=5000).fit(X)
labels = model.labels_          # -1 = noise
```

## Repository layout

```
src/            algorithm, baselines and shared code
  kscan.py              K-SCAN and K-SCAN+
  baselines.py          DBSCAN++ (our Python implementation), K-Means + noise filter, GMM + noise filter
  rho_dbscan.py         rho-approximate DBSCAN (grid version, after Gan & Tao 2015)
  sota_dpa.py           wrapper of DPA (official DADApy package)
  sota_lumbermark.py    wrapper of Lumbermark (official lumbermark package)
  protocol.py           common tuning / validation / test protocol
  splits.py             stratified split into disjoint tuning, validation and test parts
  datasets.py           download and cache of the real datasets (UCI / OpenML)
  generate_iris_1M_kde.py    builds iris1M (data/iris_1M_kde.csv)
  generate_iris_1M_noise.py  builds blobs1M (data/iris_1M_noise.csv)
experiments/    one script per experiment (see the table below)
external/dbscanpp/   original DBSCAN++ code of Jang & Jiang (MIT licence), used only for the check described below
results/        raw results (CSV), tables and figures used in the article
```

## Installation

Python 3.12, Windows 11 or Linux. Exact package versions used for the article: `requirements-lock.txt`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/kscan.py               # smoke test, should print: clusters: 2 ARI: 1.0
```

All scripts are run from the repository root. Results are appended to `results/` as they are computed,
so an interrupted script can be started again and skips what is already done.

## Data

Nothing has to be downloaded by hand:

| Dataset | Source | How it is obtained |
|---|---|---|
| iris1M | Iris (UCI), extended to 10⁶ points by class-wise KDE + 5% uniform noise | `python src/generate_iris_1M_kde.py` |
| blobs1M | 3 Gaussian clusters (`make_blobs`, 4 dimensions), 950 000 points + 5% uniform noise | file used in the article: `data_original/iris_1M_noise.csv.gz`, unpack to `data/iris_1M_noise.csv` |
| Pendigits, Letter, Shuttle, MNIST | OpenML (ids 32, 6, 40685, 554) | downloaded on first use by `src/datasets.py` |
| Covertype | UCI via `sklearn.datasets.fetch_covtype` | downloaded on first use |
| BSDS500 | Berkeley Segmentation Dataset | downloaded on first use by `experiments/e9_bsds500.py` |
| synthetic scenarios (noise, dimensionality, heterogeneous clusters) | generated inside the scripts with fixed seeds | — |

Real data are standardised; MNIST is reduced with PCA to 50 dimensions.

The file name `iris_1M_noise.csv` of blobs1M is historical: the data are not derived from Iris. `src/generate_iris_1M_noise.py` reproduces its clean part exactly; the seed of the noise in the original file is unknown, so the script writes `data/iris_1M_noise_regenerated.csv` with noise of the same distribution but different points. To reproduce the article exactly, use the original file from `data_original/`.

## Experiments

Experiment numbers follow the article. The script files keep their original working names, so the number in a
file name can differ from the number in the article.

| Article | What | Script | Results |
|---|---|---|---|
| E1 (Sec. 5.3) | quality (ARI) of 16 methods on 7 datasets, common protocol | `experiments/e1_benchmark_v2.py` | `results/e1_*.csv` |
| E2 (Sec. 4.8) | noise detection: precision, recall, FPR, F1 | `experiments/e3_noise_v2.py` | `results/e3_*.csv` |
| E3 (Sec. 4.9) | ablation of K-SCAN components | `experiments/e4_ablation_v2.py` | `results/e4_ablation*.csv` |
| E4 (Sec. 4.3) | sensitivity to ε, MinPts and k' | `experiments/e5_e7_e8_v2.py e5` | `results/e5_sensitivity.csv` |
| E5 (Sec. 4.4, 4.5, 5.2) | time and memory vs N and k' | `experiments/e6_scalability.py` | `results/e6_*.csv` |
| E6 (Sec. 4.7) | dimensionality | `experiments/e5_e7_e8_v2.py e7` | `results/e7_*.csv` |
| E7 (Sec. 5.5) | clusters of different density, size and overlapping clusters | `experiments/e5_e7_e8_v2.py e8` | `results/e8_*.csv` |
| E8 (Sec. 5.6) | image segmentation, BSDS500 (PRI, VoI, ARI, F_b) | `experiments/e9_bsds500.py` | `results/e9_*.csv` |
| E9 (Sec. 4.6) | silhouette before/after removing noise, DBCV | `experiments/e10_silhouette_v2.py` | `results/e10_*.csv` |
| Sec. 4.5 | cell radii relative to ε (part D) | `experiments/e11_recenzja.py --parts D` | `results/e11_promienie.csv` |
| Sec. 5.3 | K-SCAN, K-Means, HDBSCAN on the full datasets (part A) | `experiments/e11_recenzja.py --parts A` | `results/e11_pelne_zbiory.csv` |
| Sec. 5.4 | HDBSCAN with a wide grid (part B) | `experiments/e11_recenzja.py --parts B` | `results/e11_hdbscan_*.csv` |
| Sec. 5.4 | BIRCH + weighted DBSCAN, sample + DBSCAN + 1-NN (parts C, E) | `experiments/e11_recenzja.py --parts C E` | `results/e11_bazowe_*.csv` |
| Sec. 5.1 | DBSCAN++ with the authors' original code (part F) | `experiments/e11_recenzja.py --parts F` | `results/e11_dbscanpp_autorzy_*.csv` |

Order: E1 has to be run first, because E3, E4, E9 and `e11_recenzja.py` take the parameters selected in E1
from `results/e1_test.csv`.

### Protocol

Every dataset is split (stratified by class, noise included, seed 12345) into three disjoint parts of equal size,
min(10 000, N/4) points each: tuning, validation and test. Each method searches its grid on the tuning part (criterion: ARI),
the 5 best settings are compared on the validation part (stochastic methods: mean of 3 seeds), and the chosen setting is
tested 5 times on different test samples with seeds 0–4. Class counts in every part: `results/e1_splits.csv`.
Because parameters are tuned with true labels, the reported quality is an optimistic upper bound, identical for all methods.

### DPA

DADApy requires NumPy 1.x, so DPA was run in a separate environment (`requirements-dpa.txt`) on exactly the same
data parts:

```bash
python experiments/dump_splits_dla_dpa.py      # main environment: saves the parts to dpa_parts/
python experiments/run_dpa_chmura.py e1        # DPA environment
python experiments/run_dpa_chmura.py e3
```

### DBSCAN++ with the authors' code

`external/dbscanpp/` contains the original code from <https://github.com/jenniferjang/dbscanpp> (MIT licence, see
`external/dbscanpp/LICENSE.md`). It has to be compiled once (needs Cython and a C++ compiler):

```bash
cd external/dbscanpp
python setup.py build_ext --inplace
```

## Figures

```bash
python experiments/make_figures.py      # all result figures and tables -> results/figures, results/tables
python experiments/make_fig_stages.py   # Fig. 1-3 (stages of the algorithm)
python experiments/rys4_5_pl.py         # Fig. 4-5 with Polish labels, as in the article
python experiments/rys13_pl.py          # Fig. 13 with Polish labels, as in the article
```

## Computing environment of the article

AMD Ryzen 5 220 (6 cores, 12 threads, 3.2 GHz), 32 GB RAM, Windows 11, Python 3.12.10, CPU only.
Limits per run: 600 s and 20 GB. Seeds: split 12345, tuning 0, validation 0, 1, 2, test repetitions 0–4.
