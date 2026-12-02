# -*- coding: utf-8 -*-
"""
rho-approximate DBSCAN (Gan & Tao, SIGMOD 2015; TODS 2017) - implementacja siatkowa.

Gwarancja (sandwich): wynik jest poprawnym klastrowaniem DBSCAN dla pewnego promienia
pomiedzy eps a eps*(1+rho) - pary rdzeni w odleglosci <= eps sa zawsze polaczone,
pary w odleglosci > eps*(1+rho) nigdy.

Kroki:
 1. Siatka o boku eps/sqrt(d): punkty w jednej komorce sa od siebie <= eps.
 2. Punkty rdzeniowe: komorka z >= MinPts punktami -> wszystkie rdzeniowe;
    w pozostalych komorkach dokladne zliczanie sasiadow (KD-drzewo, count_only).
 3. Krawedzie miedzy komorkami rdzeniowymi: punkty rdzeniowe przyciagane do drobnej
    siatki o boku rho*eps/(2*sqrt(d)) (kazdy punkt przesuwa sie o <= rho*eps/4), duplikaty
    usuwane; dwie komorki laczone, gdy jakies dwa reprezentanty sa w odleglosci
    <= eps*(1+rho/2)  => spelniona gwarancja powyzej. Zapytania w paczkach -> pamiec O(N).
 4. Skladowe spojne grafu komorek = klastry; punkty nierdzeniowe -> klaster najblizszego
    punktu rdzeniowego w promieniu eps, inaczej szum (-1).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.neighbors import KDTree
from sklearn.utils.validation import check_array


class RhoApproxDBSCAN(ClusterMixin, BaseEstimator):
    def __init__(self, eps=0.5, min_samples=5, rho=0.1, chunk=4096):
        self.eps = eps
        self.min_samples = min_samples
        self.rho = rho
        self.chunk = chunk

    @staticmethod
    def _cells(keys):
        _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        return inv.ravel(), cnt

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float64)
        n, d = X.shape
        eps, ms = float(self.eps), int(self.min_samples)
        lo = X.min(axis=0)

        # 1. siatka gruba
        side = eps / np.sqrt(d)
        cell, cnt = self._cells(np.floor((X - lo) / side).astype(np.int64))

        # 2. punkty rdzeniowe
        core = cnt[cell] >= ms
        sparse_idx = np.flatnonzero(~core)
        if len(sparse_idx):
            tree = KDTree(X)
            for i in range(0, len(sparse_idx), self.chunk):
                j = sparse_idx[i:i + self.chunk]
                core[j] = tree.query_radius(X[j], eps, count_only=True) >= ms
        self.core_sample_indices_ = np.flatnonzero(core)
        labels = np.full(n, -1, dtype=np.int64)
        if not core.any():
            self.labels_ = labels
            return self

        # 3. reprezentanty rdzeni na drobnej siatce (+ id komorki grubej w kluczu)
        ci = self.core_sample_indices_
        fine = max(self.rho, 1e-6) * eps / (2 * np.sqrt(d))
        fkeys = np.floor((X[ci] - lo) / fine).astype(np.int64)
        key = np.column_stack([cell[ci], fkeys])
        uk, first = np.unique(key, axis=0, return_index=True)
        rep = (uk[:, 1:] + 0.5) * fine + lo
        rep_cell = uk[:, 0]
        r = eps * (1 + self.rho / 2)
        tree_r = KDTree(rep)
        n_cells = int(cell.max()) + 1
        codes = []
        for i in range(0, len(rep), self.chunk):
            nb = tree_r.query_radius(rep[i:i + self.chunk], r)
            a = np.repeat(rep_cell[i:i + self.chunk], [len(v) for v in nb])
            b = rep_cell[np.concatenate(nb)]
            m = a < b                                   # tylko pary miedzy roznymi komorkami
            if m.any():
                codes.append(np.unique(a[m] * n_cells + b[m]))   # kodowanie pary w int64
        if codes:
            c = np.unique(np.concatenate(codes))
            g = coo_matrix((np.ones(len(c)), (c // n_cells, c % n_cells)), shape=(n_cells, n_cells))
        else:
            g = coo_matrix((n_cells, n_cells))
        _, comp = connected_components(g, directed=False)
        core_cells = np.unique(cell[ci])
        remap = -np.ones(n_cells, dtype=np.int64)
        u = np.unique(comp[core_cells])
        remap[core_cells] = np.searchsorted(u, comp[core_cells])
        labels[ci] = remap[cell[ci]]

        # 4. punkty brzegowe
        nc = np.flatnonzero(~core)
        if len(nc):
            dist, j = KDTree(X[ci]).query(X[nc], k=1)
            ok = dist[:, 0] <= eps
            labels[nc[ok]] = labels[ci[j[ok, 0]]]
        self.labels_ = labels
        return self


if __name__ == "__main__":
    # test zgodnosci z dokladnym DBSCAN
    from sklearn.cluster import DBSCAN
    from sklearn.datasets import make_blobs, make_moons
    from sklearn.metrics import adjusted_rand_score as ari
    for name, (X, _) in {"moons": make_moons(20000, noise=0.06, random_state=0),
                         "blobs8d": make_blobs(20000, 8, centers=5, random_state=0)}.items():
        eps = 0.08 if name == "moons" else 1.2
        ref = DBSCAN(eps=eps, min_samples=10).fit(X).labels_
        for rho in (0.001, 0.1, 0.5):
            lab = RhoApproxDBSCAN(eps, 10, rho).fit(X).labels_
            print(f"{name:8s} rho={rho:<5} ARI vs DBSCAN = {ari(ref, lab):.4f}  "
                  f"klastry {len(set(lab)) - (-1 in lab)} vs {len(set(ref)) - (-1 in ref)}")
