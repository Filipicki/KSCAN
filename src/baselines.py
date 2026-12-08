from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.neighbors import NearestNeighbors


class DBSCANPP(ClusterMixin, BaseEstimator):

    def __init__(self, eps=0.5, min_samples=5, p=0.1, random_state=None):
        self.eps = eps
        self.min_samples = min_samples
        self.p = p
        self.random_state = random_state

    def fit(self, X, y=None):
        X = np.asarray(X)
        n = len(X)
        rng = np.random.default_rng(self.random_state)
        m = max(1, int(np.ceil(self.p * n)))
        cand = rng.choice(n, m, replace=False)

        nn_all = NearestNeighbors().fit(X)
        counts = np.array([len(r) for r in
                           nn_all.radius_neighbors(X[cand], radius=self.eps,
                                                   return_distance=False)])
        cores = cand[counts >= self.min_samples]
        labels = -np.ones(n, dtype=int)
        if len(cores) == 0:
            self.labels_ = labels
            return self

        C = X[cores]
        nn_c = NearestNeighbors().fit(C)
        G = nn_c.radius_neighbors_graph(C, radius=self.eps, mode="connectivity")
        _, core_lab = connected_components(G, directed=False)

        d, idx = nn_c.kneighbors(X, n_neighbors=1)
        ok = d[:, 0] <= self.eps
        labels[ok] = core_lab[idx[ok, 0]]
        self.core_sample_indices_ = cores
        self.labels_ = labels
        return self


class KMeansOutlier(ClusterMixin, BaseEstimator):

    def __init__(self, n_clusters=3, factor=3.0, random_state=None):
        self.n_clusters = n_clusters
        self.factor = factor
        self.random_state = random_state

    def fit(self, X, y=None):
        from sklearn.cluster import KMeans
        X = np.asarray(X)
        km = KMeans(self.n_clusters, n_init=10, random_state=self.random_state).fit(X)
        lab = km.labels_.copy()
        d = np.linalg.norm(X - km.cluster_centers_[lab], axis=1)
        for c in range(self.n_clusters):
            m = lab == c
            if m.any():
                med = np.median(d[m])
                lab[m & (d > self.factor * med)] = -1
        self.labels_ = lab
        return self


class GMMOutlier(ClusterMixin, BaseEstimator):

    def __init__(self, n_components=3, covariance_type="full", alpha=0.01,
                 noise_component=False, random_state=None):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.alpha = alpha
        self.noise_component = noise_component
        self.random_state = random_state

    def fit(self, X, y=None):
        from scipy.stats import chi2
        from sklearn.mixture import GaussianMixture
        X = np.asarray(X, dtype=np.float64)
        k = self.n_components + (1 if self.noise_component else 0)
        g = GaussianMixture(k, covariance_type=self.covariance_type,
                            reg_covar=1e-3, random_state=self.random_state).fit(X)
        lab = g.predict(X)
        diff = X - g.means_[lab]
        pc = g.precisions_cholesky_
        if self.covariance_type == "full":
            m2 = np.einsum("ij,ijk->ik", diff, pc[lab]) ** 2
        else:
            m2 = (diff * pc[lab]) ** 2
        m2 = m2.sum(1)
        out = m2 > chi2.ppf(1 - self.alpha, X.shape[1])
        if self.noise_component:
            cov = g.covariances_
            logdet = (np.linalg.slogdet(cov)[1] if self.covariance_type == "full"
                      else np.log(cov).sum(1))
            out |= lab == int(np.argmax(logdet))
        lab = lab.copy()
        lab[out] = -1
        self.labels_ = lab
        return self
