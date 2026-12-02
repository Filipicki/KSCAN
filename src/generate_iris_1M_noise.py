# -*- coding: utf-8 -*-
"""
Odtworzenie zbioru iris_1M_noise.csv (reprodukowalnosc - Rec. 3, Rec. 4).

Ustalone na podstawie analizy oryginalnego pliku (2026-11-07):
  * czesc czysta (950 000 pkt) to DOKLADNIE
        make_blobs(n_samples=950_000, centers=3, n_features=4,
                   cluster_std=0.8, random_state=42)
    -> 3 izotropowe klastry gaussowskie (korelacje wewnatrzklasowe ~0),
       srodki losowane z [-10, 10]^4; zgodnosc z oryginalem do 1e-15.
       To NIE jest estymacja KDE zbioru Iris - opis w artykule trzeba poprawic.
  * szum: 50 000 pkt (5%, nie 4.5%), rozklad jednostajny w prostopadloscianie
    wyznaczonym przez min/max czesci czystej, etykieta -1.
    Ziarno szumu w oryginale nieznane -> tu random_state=42 (te same wlasnosci
    statystyczne, inne konkretne wartosci).
  * calosc przetasowana.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_blobs

OUT = Path(__file__).resolve().parents[1] / "data" / "iris_1M_noise_regenerated.csv"


def generate(n_clean=950_000, n_noise=50_000, seed=42):
    X, y = make_blobs(n_samples=n_clean, centers=3, n_features=4,
                      cluster_std=0.8, random_state=seed)
    rng = np.random.default_rng(seed)
    Xn = rng.uniform(X.min(0), X.max(0), size=(n_noise, X.shape[1]))
    X = np.vstack([X, Xn])
    y = np.concatenate([y, -np.ones(n_noise, dtype=int)])
    idx = rng.permutation(len(X))
    cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    df = pd.DataFrame(X[idx], columns=cols)
    df["target"] = y[idx]
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv(OUT, index=False)
    print(df["target"].value_counts().sort_index(), "\nzapisano:", OUT)
