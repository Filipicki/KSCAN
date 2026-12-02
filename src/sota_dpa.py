# -*- coding: utf-8 -*-
"""
DPA - Density Peaks Advanced (d'Errico, Facco, Laio, Rodriguez, "Automatic topography of
high-dimensional data sets by non-parametric density peak clustering", Information Sciences 560
(2021) 476-492).
Metoda SOTA do porownania (Rec. 1/2/5 - "state-of-the-art").

Uzywa oficjalnej implementacji autorow: pakiet `dadapy` (Glielmo et al., Patterns 2022).
Kroki DPA: (1) wymiar wewnetrzny 2NN, (2) nieparametryczna gestosc PAk z adaptacyjnym k,
(3) szczyty gestosci + laczenie klastrow, ktorych siodlo jest statystycznie nieodroznialne
od szczytu (parametr Z = poziom ufnosci), (4) opcjonalnie halo -> szum (-1).

UWAGA: dadapy wymaga numpy < 2 (rozszerzenia Cython) - liczone w osobnym srodowisku
(requirements-dpa.txt). Gdy dadapy nie ma, E1 po prostu pomija DPA.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin


class DPA(ClusterMixin, BaseEstimator):
    def __init__(self, Z=1.65, halo=False, maxk=100):
        self.Z = Z
        self.halo = halo
        self.maxk = maxk

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.jitter_ = False
        # PAk liczy logarytmy odleglosci: identyczne lub prawie identyczne punkty (Letter, Shuttle)
        # zawieszaja estymator albo wywracaja laczenie szczytow -> wtedy maly szum 0.01
        # (dane standaryzowane; krok siatki Letter ~0.3). Odnotowane w pracy.
        if len(np.unique(X, axis=0)) < len(X):
            return self._run(self._jit(X))
        try:
            return self._run(X)
        except ValueError:
            return self._run(self._jit(X))

    def _jit(self, X):
        self.jitter_ = True
        return X + np.random.default_rng(0).normal(0, 1e-2, X.shape)

    def _run(self, X):
        from dadapy import Data
        d = Data(X, verbose=False)
        d.compute_distances(maxk=min(self.maxk, len(X) - 1))
        d.compute_id_2NN()
        d.compute_density_PAk()
        d.compute_clustering_ADP(Z=self.Z, halo=self.halo)
        lab = np.asarray(d.cluster_assignment, dtype=int)
        lab[lab < 0] = -1
        self.labels_ = lab
        self.intrinsic_dim_ = float(d.intrinsic_dim)
        return self


def available():
    try:
        import dadapy  # noqa: F401
        return True
    except Exception:
        return False
