# -*- coding: utf-8 -*-
"""
Lumbermark (M. Gagolewski, "Lumbermark: Resistant Clustering by Chopping Up Mutual
Reachability Minimum Spanning Trees", arXiv:2604.07143, 2026) - druga metoda SOTA.

Dzieli minimalne drzewo rozpinajace liczone na odleglosci wzajemnej osiagalnosci (jak w HDBSCAN):
odcina duze galezie polaczone "wystajacymi" krawedziami; minimalny rozmiar klastra
= min_cluster_factor * n / k. Wymaga podania liczby klastrow k (jak K-Means, GMM).
Nie oznacza szumu (kazdy punkt dostaje klaster) - w metrykach szumu wypada jak K-Means.

Oficjalna implementacja autora: pakiet `lumbermark` (C++, PyPI):  pip install lumbermark
Parametry zalecane przez autora: M = 5, min_cluster_factor = 0.25.
"""
import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin


class Lumbermark(ClusterMixin, BaseEstimator):
    def __init__(self, n_clusters=2, M=5, min_cluster_factor=0.25):
        self.n_clusters = n_clusters
        self.M = M
        self.min_cluster_factor = min_cluster_factor

    def fit(self, X, y=None):
        import lumbermark
        X = np.ascontiguousarray(X, dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = lumbermark.Lumbermark(n_clusters=self.n_clusters, M=self.M,
                                      min_cluster_factor=self.min_cluster_factor).fit(X)
        self.labels_ = np.asarray(m.labels_, dtype=int)
        self.n_clusters_ = int(m.n_clusters_)
        return self


def available():
    try:
        import lumbermark  # noqa: F401
        return True
    except Exception:
        return False
