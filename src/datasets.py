from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_covtype, fetch_openml
from sklearn.preprocessing import LabelEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(exist_ok=True)

REAL_DATASETS = {
    "pendigits": ("openml", 32),
    "shuttle":   ("openml", 40685),
    "letter":    ("openml", 6),
    "mnist":     ("openml", 554),
    "covtype":   ("sklearn", None),
}


def load(name: str, scale: bool = True):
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
            try:
                b = fetch_openml(data_id=ident, as_frame=False, parser="liac-arff",
                                 data_home=str(DATA_DIR / "_sk"))
                X, y = b.data, b.target
            except Exception as e:
                print(f"  liac-arff failed ({e}); probuje parser pandas")
                b = fetch_openml(data_id=ident, as_frame=True, parser="pandas",
                                 data_home=str(DATA_DIR / "_sk"))
                X = b.data.astype("float32").to_numpy()
                y = b.target.astype(str).to_numpy()
            if hasattr(X, "toarray"):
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
