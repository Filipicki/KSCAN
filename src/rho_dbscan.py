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

        side = eps / np.sqrt(d)
        cell, cnt = self._cells(np.floor((X - lo) / side).astype(np.int64))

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
            m = a < b
            if m.any():
                codes.append(np.unique(a[m] * n_cells + b[m]))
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

        nc = np.flatnonzero(~core)
        if len(nc):
            dist, j = KDTree(X[ci]).query(X[nc], k=1)
            ok = dist[:, 0] <= eps
            labels[nc[ok]] = labels[ci[j[ok, 0]]]
        self.labels_ = labels
        return self


if __name__ == "__main__":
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
                  f"clusters {len(set(lab)) - (-1 in lab)} vs {len(set(ref)) - (-1 in ref)}")
