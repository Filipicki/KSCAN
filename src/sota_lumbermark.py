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
        import lumbermark
        return True
    except Exception:
        return False
