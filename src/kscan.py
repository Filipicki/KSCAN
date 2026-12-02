# -*- coding: utf-8 -*-
"""
K-SCAN: hybrid clustering = Mini-Batch K-Means (compression) + weighted DBSCAN
(structure) + label propagation.

Jedna, kanoniczna implementacja do wszystkich eksperymentow w artykule.

Ustawienia domyslne == algorytm opisany w artykule (Algorithm 1):
    weighted=True, point_outlier_factor=None, reassign_noise=False

Opcjonalne rozszerzenia (domyslnie WYLACZONE -> nie zmieniaja wynikow z pracy,
a nadaja sie wprost do eksperymentu ablacyjnego, o ktory prosi Rec. 4):
    * point_outlier_factor  - detekcja szumu na poziomie PUNKTU (Rec. 3, uwaga 2):
                              punkt jest szumem, gdy jego odleglosc od wlasnego
                              centroidu > factor * eps.
    * reassign_noise        - odzyskiwanie punktow brzegowych: punkty z
                              mikro-klastrow oznaczonych jako szum dostaja etykiete
                              najblizszego centroidu-klastra, jesli leza w promieniu eps.
    * min_cluster_frac      - scalanie malych klastrow (przeciw nadfragmentacji): klaster,
                              ktorego masa (suma wag centroidow) < min_cluster_frac * N,
                              zostaje dolaczony do klastra, do ktorego nalezy najblizszy
                              centroid z duzego klastra. Dziala na k' centroidach - koszt
                              pomijalny wobec etapu 1.
    * min_core_weight       - prog wagi rdzenia (przeciw "lancuchom" przez szum): centroid moze
                              byc rdzeniem tylko, gdy jego waga >= min_core_weight * srednia waga.
                              Lekkie centroidy w szumie miedzy klastrami (typowe przy malym N/k')
                              nie skleja wtedy klastrow; moga byc co najwyzej punktami brzegowymi.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import DBSCAN, MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.validation import check_array, check_is_fitted


class KSCAN(ClusterMixin, BaseEstimator):
    """K-SCAN clustering.

    Parameters
    ----------
    n_micro_clusters : int
        Budzet mikro-klastrow k'. Przycinany do liczby probek.
    eps : float
        Promien sasiedztwa DBSCAN liczony miedzy centroidami.
    min_samples : int
        Prog gestosci. Przy weighted=True oznacza liczbe ORYGINALNYCH punktow
        (suma wag w sasiedztwie), przy weighted=False liczbe centroidow.
    weighted : bool
        Czy przekazywac do DBSCAN wagi centroidow (liczebnosci komorek Voronoia).
    batch_size, n_init, max_iter : parametry MiniBatchKMeans.
    point_outlier_factor : float or None
        Rozszerzenie: punkt-szum, gdy ||x - c(x)|| > factor * eps.
    reassign_noise : bool
        Rozszerzenie: odzyskiwanie punktow z mikro-klastrow-szumu.
    random_state : int or None
    """

    def __init__(
        self,
        n_micro_clusters=1000,
        eps=0.3,
        min_samples=5,
        weighted=True,
        batch_size=2048,
        n_init=3,
        max_iter=100,
        point_outlier_factor=None,
        reassign_noise=False,
        min_cluster_frac=None,
        min_core_weight=None,
        random_state=42,
    ):
        self.n_micro_clusters = n_micro_clusters
        self.eps = eps
        self.min_samples = min_samples
        self.weighted = weighted
        self.batch_size = batch_size
        self.n_init = n_init
        self.max_iter = max_iter
        self.point_outlier_factor = point_outlier_factor
        self.reassign_noise = reassign_noise
        self.min_cluster_frac = min_cluster_frac
        self.min_core_weight = min_core_weight
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X, y=None):
        X = check_array(X, dtype=[np.float64, np.float32])
        n = X.shape[0]
        k = int(min(self.n_micro_clusters, n))

        # Etap 1: kompresja
        self.mbk_ = MiniBatchKMeans(
            n_clusters=k,
            batch_size=self.batch_size,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(X)
        self.micro_centroids_ = self.mbk_.cluster_centers_
        self.micro_labels_ = self.mbk_.labels_
        self.weights_ = np.bincount(self.micro_labels_, minlength=k)

        # Etap 2: (wazony) DBSCAN na centroidach
        if self.min_core_weight:
            self.meta_labels_ = self._weighted_dbscan_core_filter()
        else:
            self.dbscan_ = DBSCAN(eps=self.eps, min_samples=self.min_samples)
            sw = self.weights_ if self.weighted else None
            self.dbscan_.fit(self.micro_centroids_, sample_weight=sw)
            self.meta_labels_ = self.dbscan_.labels_.copy()
        if self.min_cluster_frac:
            self.meta_labels_ = self._merge_small(self.meta_labels_, n)

        # Etap 3: propagacja (+ opcjonalne rozszerzenia)
        self.labels_ = self._propagate(X, self.micro_labels_)
        self.n_clusters_ = int(len(set(self.labels_.tolist()) - {-1}))
        return self

    # -------------------------------------------------------------- predict
    def predict(self, X):
        """Etykiety dla nowych danych (bez ponownego uczenia)."""
        check_is_fitted(self, "meta_labels_")
        X = check_array(X, dtype=[np.float64, np.float32])
        return self._propagate(X, self.mbk_.predict(X))

    # ------------------------------------------------------------- helpers
    def _weighted_dbscan_core_filter(self):
        """Wazony DBSCAN na centroidach z dodatkowym progiem wagi rdzenia.
        Przy min_core_weight=0 daje te same klastry co DBSCAN(sample_weight=wagi)."""
        from scipy.sparse.csgraph import connected_components
        C = self.micro_centroids_
        w = self.weights_.astype(float) if self.weighted else np.ones(len(C))
        G = NearestNeighbors(radius=self.eps).fit(C).radius_neighbors_graph(C, mode="connectivity")
        core = (G @ w >= self.min_samples) & (w >= self.min_core_weight * w.mean())
        lab = np.full(len(C), -1)
        if not core.any():
            return lab
        ci = np.flatnonzero(core)
        _, cc = connected_components(G[ci][:, ci], directed=False)
        lab[ci] = cc
        nc = np.flatnonzero(~core)
        if len(nc):
            d, j = NearestNeighbors(n_neighbors=1).fit(C[ci]).kneighbors(C[nc])
            ok = d[:, 0] <= self.eps
            lab[nc[ok]] = cc[j[ok, 0]]
        return lab

    def _merge_small(self, meta, n):
        """Scala klastry o masie < min_cluster_frac * N z najblizszym duzym klastrem."""
        meta = meta.copy()
        thr = self.min_cluster_frac * n
        labs = [c for c in np.unique(meta) if c != -1]
        if len(labs) < 2:
            return meta
        mass = {c: self.weights_[meta == c].sum() for c in labs}
        big = [c for c in labs if mass[c] >= thr]
        if not big:                               # wszystkie male -> zostaje najwiekszy
            big = [max(labs, key=mass.get)]
        small = [c for c in labs if c not in big]
        if small:
            big_idx = np.flatnonzero(np.isin(meta, big))
            nn = NearestNeighbors(n_neighbors=1).fit(self.micro_centroids_[big_idx])
            for c in small:
                idx = np.flatnonzero(meta == c)
                _, j = nn.kneighbors(self.micro_centroids_[idx])
                # caly maly klaster idzie do klastra najblizszego centroidu (glosowanie)
                target = np.bincount(meta[big_idx[j[:, 0]]]).argmax()
                meta[idx] = target
        # przenumerowanie 0..K-1 (szum zostaje -1)
        keep = [c for c in np.unique(meta) if c != -1]
        remap = {c: i for i, c in enumerate(keep)}
        return np.array([remap.get(c, -1) for c in meta])

    def _propagate(self, X, micro_labels):
        labels = self.meta_labels_[micro_labels].copy()

        if self.reassign_noise:
            in_cluster = self.meta_labels_ != -1
            noise_pts = labels == -1
            if in_cluster.any() and noise_pts.any():
                nn = NearestNeighbors(n_neighbors=1).fit(self.micro_centroids_[in_cluster])
                d, idx = nn.kneighbors(X[noise_pts])
                cand = self.meta_labels_[in_cluster][idx[:, 0]]
                ok = d[:, 0] <= self.eps
                sub = labels[noise_pts]
                sub[ok] = cand[ok]
                labels[noise_pts] = sub

        if self.point_outlier_factor is not None:
            dist = np.linalg.norm(X - self.micro_centroids_[micro_labels], axis=1)
            labels[dist > self.point_outlier_factor * self.eps] = -1

        return labels


if __name__ == "__main__":
    # szybki test dymny
    from sklearn.datasets import make_moons
    from sklearn.metrics import adjusted_rand_score
    from sklearn.preprocessing import StandardScaler

    X, y = make_moons(n_samples=5000, noise=0.05, random_state=42)
    X = StandardScaler().fit_transform(X)
    m = KSCAN(n_micro_clusters=100, eps=0.25, min_samples=5).fit(X)
    print("clusters:", m.n_clusters_, "ARI:", round(adjusted_rand_score(y, m.labels_), 4))
