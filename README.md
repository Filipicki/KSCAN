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

Python [1] 3.12 with NumPy [2], SciPy [3], scikit-learn [4], pandas [5], Matplotlib [6], hdbscan [7], and lumbermark [8, 9]. Package versions: `requirements-lock.txt`.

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
| iris1M | Iris [10, 11], kernel density estimation [12] | `python src/generate_iris_1M_kde.py` |
| blobs1M | `make_blobs` (scikit-learn [4]) | `data_original/iris_1M_noise.csv.gz`, unpacked to `data/iris_1M_noise.csv` |
| Pendigits | [13, 14], OpenML ID 32 [15] | `src/datasets.py` |
| Letter | [16, 17], OpenML ID 6 [15] | `src/datasets.py` |
| Shuttle | [18, 19], OpenML ID 40685 [15] | `src/datasets.py` |
| MNIST | [20, 21], OpenML ID 554 [15] | `src/datasets.py` |
| Covertype | [22, 23], `sklearn.datasets.fetch_covtype` [4] | `src/datasets.py` |
| BSDS500 | Berkeley Segmentation Data Set and Benchmarks 500 [24, 25] | `experiments/e9_bsds500.py` |

The real datasets come from the UCI Machine Learning Repository [26] and OpenML [15].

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

DPA [27] uses the DADApy package [28] (environment from `requirements-dpa.txt`):

```bash
python experiments/dump_splits_dla_dpa.py
python experiments/run_dpa_chmura.py e1
python experiments/run_dpa_chmura.py e3
```

DBSCAN++ code of Jang and Jiang [29, 30] (MIT license, `external/dbscanpp/LICENSE.md`):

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

ρ-approximate DBSCAN [31] is implemented in `src/rho_dbscan.py`; the authors' executable program is available on their website [32].

## References

1. G. van Rossum and F.L. Drake. *Python 3 Reference Manual*. CreateSpace, Scotts Valley, CA, (2009). <https://www.python.org>.
2. C.R. Harris, K.J. Millman, S.J. van der Walt, et al. Array programming with NumPy. *Nature*, 585(7825):357–362, (2020). <https://doi.org/10.1038/s41586-020-2649-2>.
3. P. Virtanen, R. Gommers, T.E. Oliphant, et al. SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17(3):261–272, (2020). <https://doi.org/10.1038/s41592-019-0686-2>.
4. F. Pedregosa, G. Varoquaux, A. Gramfort, V. Michel, B. Thirion, O. Grisel, M. Blondel, P. Prettenhofer, R. Weiss, V. Dubourg, J. Vanderplas, A. Passos, D. Cournapeau, M. Brucher, M. Perrot, and É. Duchesnay. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12(85):2825–2830, (2011). <https://www.jmlr.org/papers/v12/pedregosa11a.html>.
5. W. McKinney. Data structures for statistical computing in Python. In *Proceedings of the 9th Python in Science Conference*, pages 56–61, (2010). <https://doi.org/10.25080/Majora-92bf1922-00a>.
6. J.D. Hunter. Matplotlib: a 2D graphics environment. *Computing in Science & Engineering*, 9(3):90–95, (2007). <https://doi.org/10.1109/MCSE.2007.55>.
7. L. McInnes, J. Healy, and S. Astels. hdbscan: hierarchical density based clustering. *Journal of Open Source Software*, 2(11):205, (2017). <https://doi.org/10.21105/joss.00205>.
8. M. Gagolewski. Lumbermark: resistant clustering by chopping up mutual reachability minimum spanning trees. arXiv preprint arXiv:2604.07143, (2026). <https://doi.org/10.48550/arXiv.2604.07143>.
9. M. Gagolewski. lumbermark. Python package, GitHub repository. <https://github.com/gagolews/lumbermark>.
10. R.A. Fisher. The use of multiple measurements in taxonomic problems. *Annals of Eugenics*, 7(2):179–188, (1936). <https://doi.org/10.1111/j.1469-1809.1936.tb02137.x>.
11. R.A. Fisher. Iris. Dataset, UCI Machine Learning Repository, (1936). <https://doi.org/10.24432/C56C76>.
12. B.W. Silverman. *Density Estimation for Statistics and Data Analysis*. Routledge, New York, (2018). <https://doi.org/10.1201/9781315140919>.
13. F. Alimoğlu and E. Alpaydın. Combining multiple representations for pen-based handwritten digit recognition. *Turkish Journal of Electrical Engineering and Computer Sciences*, 9(1):1–12, (2001). <https://journals.tubitak.gov.tr/elektrik/vol9/iss1/1>.
14. E. Alpaydin and F. Alimoglu. Pen-based recognition of handwritten digits. Dataset, UCI Machine Learning Repository, (1996). <https://doi.org/10.24432/C5MG6K>.
15. J. Vanschoren, J.N. van Rijn, B. Bischl, and L. Torgo. OpenML: networked science in machine learning. *ACM SIGKDD Explorations Newsletter*, 15(2):49–60, (2014). <https://doi.org/10.1145/2641190.2641198>.
16. P.W. Frey and D.J. Slate. Letter recognition using Holland-style adaptive classifiers. *Machine Learning*, 6(2):161–182, (1991). <https://doi.org/10.1007/BF00114162>.
17. D. Slate. Letter recognition. Dataset, UCI Machine Learning Repository, (1991). <https://doi.org/10.24432/C5ZP40>.
18. D. Michie, D.J. Spiegelhalter, and C.C. Taylor, editors. *Machine Learning, Neural and Statistical Classification*. Ellis Horwood, Chichester, (1994). <https://www1.maths.leeds.ac.uk/~charles/statlog/>.
19. Statlog (Shuttle). Dataset, UCI Machine Learning Repository. <https://doi.org/10.24432/C5WS31>.
20. Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner. Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11):2278–2324, (1998). <https://doi.org/10.1109/5.726791>.
21. Y. LeCun, C. Cortes, and C.J.C. Burges. MNIST. OpenML dataset 554. <https://www.openml.org/d/554>.
22. J.A. Blackard and D.J. Dean. Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. *Computers and Electronics in Agriculture*, 24(3):131–151, (1999). <https://doi.org/10.1016/S0168-1699(99)00046-0>.
23. J. Blackard. Covertype. Dataset, UCI Machine Learning Repository, (1998). <https://doi.org/10.24432/C50K5N>.
24. P. Arbeláez, M. Maire, C. Fowlkes, and J. Malik. Contour detection and hierarchical image segmentation. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 33(5):898–916, (2011). <https://doi.org/10.1109/TPAMI.2010.161>.
25. P. Arbeláez, M. Maire, C. Fowlkes, and J. Malik. The Berkeley Segmentation Data Set and Benchmarks 500 (BSDS500). University of California, Berkeley, (2011). <https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html>.
26. D. Dua and C. Graff. UCI machine learning repository. University of California, Irvine, School of Information and Computer Sciences, (2017). <https://archive.ics.uci.edu>.
27. M. d'Errico, E. Facco, A. Laio, and A. Rodriguez. Automatic topography of high-dimensional data sets by non-parametric density peak clustering. *Information Sciences*, 560:476–492, (2021). <https://doi.org/10.1016/j.ins.2021.01.010>.
28. A. Glielmo, I. Macocco, D. Doimo, M. Carli, C. Zeni, R. Wild, M. d'Errico, A. Rodriguez, and A. Laio. DADApy: distance-based analysis of data-manifolds in Python. *Patterns*, 3(10):100589, (2022). <https://doi.org/10.1016/j.patter.2022.100589>.
29. J. Jang and H. Jiang. DBSCAN++: towards fast and scalable density clustering. In *Proceedings of the 36th International Conference on Machine Learning*, volume 97 of *Proceedings of Machine Learning Research*, pages 3019–3029. PMLR, (2019). <https://proceedings.mlr.press/v97/jang19a.html>.
30. J. Jang. dbscanpp: source code of DBSCAN++. GitHub repository. <https://github.com/jenniferjang/dbscanpp>.
31. J. Gan and Y. Tao. DBSCAN revisited: mis-claim, un-fixability, and approximation. In *Proceedings of the 2015 ACM SIGMOD International Conference on Management of Data*, pages 519–530. ACM, (2015). <https://doi.org/10.1145/2723372.2737792>.
32. J. Gan and Y. Tao. Approximate DBSCAN: executable program. Project website. <https://sites.google.com/view/approxdbscan>.
