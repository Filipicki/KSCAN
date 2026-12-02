# -*- coding: utf-8 -*-
"""Ladowanie zbiorow danych z cache w folderze data/ (pobierane raz z OpenML / sklearn)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_covtype, fetch_openml
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(exist_ok=True)

# nazwa -> (zrodlo, identyfikator)
REAL_DATASETS = {
    "pendigits": ("openml", 32),     # 10 992 x 16, 10 klas
    "shuttle":   ("openml", 40685),  # 58 000 x 9, 7 klas (silnie niezbalansowany)
    "letter":    ("openml", 6),      # 20 000 x 16, 26 klas
    "mnist":     ("openml", 554),    # 70 000 x 784, 10 klas
    "covtype":   ("sklearn", None),  # 581 012 x 54, 7 klas
}


def load(name: str, scale: bool = True):
    """Zwraca (X, y) jako float32 / int; X standaryzowane, jesli scale=True."""
    cache = DATA_DIR / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        X, y = d["X"], d["y"]
    else:
        src, ident = REAL_DATASETS[name]
        print(f"[pobieranie] {name} ...")
        if src == "sklearn":
            b = fetch_covtype(data_home=str(DATA_DIR / "_sk"))
            X, y = b.data, b.target
        else:
            # parser "liac-arff" omija blad sklearn 1.9 + pandas 3 (strip_single_quotes)
            try:
                b = fetch_openml(data_id=ident, as_frame=False, parser="liac-arff",
                                 data_home=str(DATA_DIR / "_sk"))
                X, y = b.data, b.target
            except Exception as e:  # zapasowo: ramka pandas i reczna konwersja
                print(f"  liac-arff nie zadzialal ({e}); probuje parser pandas")
                b = fetch_openml(data_id=ident, as_frame=True, parser="pandas",
                                 data_home=str(DATA_DIR / "_sk"))
                X = b.data.astype("float32").to_numpy()
                y = b.target.astype(str).to_numpy()
            if hasattr(X, "toarray"):  # macierz rzadka -> gesta
                X = X.toarray()
        X = np.asarray(X, dtype=np.float32)
        y = LabelEncoder().fit_transform(np.asarray(y)).astype(np.int32)
        np.savez_compressed(cache, X=X, y=y)
    if scale:
        X = StandardScaler().fit_transform(X).astype(np.float32)
    return X, y


if __name__ == "__main__":
    for n in ["pendigits", "shuttle", "letter", "mnist", "covtype"]:
        X, y = load(n)
        print(f"{n:10s} N={X.shape[0]:>7d} d={X.shape[1]:>4d} klasy={len(np.unique(y))}")
