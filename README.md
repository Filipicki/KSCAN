# K-SCAN

Code and results for the article: F. Kosiorowski, G. Sroka, *The K-SCAN clustering algorithm*.

```python
from kscan import KSCAN
model = KSCAN(n_micro_clusters=1000, eps=0.3, min_samples=5000).fit(X)
labels = model.labels_
```

## Repository layout

```
src/
  kscan.py
  baselines.py
  rho_dbscan.py
  sota_dpa.py
  sota_lumbermark.py
  protocol.py
  splits.py
  datasets.py
  progress.py
  generate_iris_1M_kde.py
  generate_iris_1M_noise.py
experiments/
external/dbscanpp/
results/
data_original/
```

## Installation

Python 3.12. Package versions: `requirements-lock.txt`.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/kscan.py
```

All scripts are run from the repository root.

## Data

| Dataset | Source | How it is obtained |
|---|---|---|
| iris1M | Iris (UCI) | `python src/generate_iris_1M_kde.py` |
| blobs1M | `make_blobs` (scikit-learn) | `data_original/iris_1M_noise.csv.gz`, unpacked to `data/iris_1M_noise.csv` |
| Pendigits, Letter, Shuttle, MNIST | OpenML (IDs 32, 6, 40685, 554) | `src/datasets.py` |
| Covertype | UCI, `sklearn.datasets.fetch_covtype` | `src/datasets.py` |
| BSDS500 | Berkeley Segmentation Data Set and Benchmarks 500 | `experiments/e9_bsds500.py` |

## Experiments

| Article | Script | Results |
|---|---|---|
| E1 (Section 5.3) | `experiments/e1_benchmark_v2.py` | `results/e1_*.csv` |
| E2 (Section 4.8) | `experiments/e3_noise_v2.py` | `results/e3_*.csv` |
| E3 (Section 4.9) | `experiments/e4_ablation_v2.py` | `results/e4_ablation*.csv` |
| E4 (Section 4.3) | `experiments/e5_e7_e8_v2.py e5` | `results/e5_sensitivity.csv` |
| E5 (Sections 4.4, 4.5, 5.2) | `experiments/e6_scalability.py` | `results/e6_*.csv` |
| E6 (Section 4.7) | `experiments/e5_e7_e8_v2.py e7` | `results/e7_*.csv` |
| E7 (Section 5.5) | `experiments/e5_e7_e8_v2.py e8` | `results/e8_*.csv` |
| E8 (Section 5.6) | `experiments/e9_bsds500.py` | `results/e9_*.csv` |
| E9 (Section 4.6) | `experiments/e10_silhouette_v2.py` | `results/e10_*.csv` |
| Sections 4.5, 5.1, 5.3, 5.4 | `experiments/e11_recenzja.py --parts A B C D E F` | `results/e11_*.csv` |

E1 is run first; E3, E4, E9 and `e11_recenzja.py` read the parameters selected in E1 from `results/e1_test.csv`.

DPA (environment from `requirements-dpa.txt`):

```bash
python experiments/dump_splits_dla_dpa.py
python experiments/run_dpa_chmura.py e1
python experiments/run_dpa_chmura.py e3
```

DBSCAN++ code of Jang and Jiang (<https://github.com/jenniferjang/dbscanpp>, MIT licence, `external/dbscanpp/LICENSE.md`):

```bash
cd external/dbscanpp
python setup.py build_ext --inplace
```

## Figures

```bash
python experiments/make_figures.py
python experiments/make_fig_stages.py
python experiments/rys4_5_pl.py
python experiments/rys13_pl.py
```
