# -*- coding: utf-8 -*-
"""
Iris-1M (KDE): rozszerzenie PRAWDZIWEGO zbioru Iris (UCI, 150 x 4) do 1 mln rekordow.

Procedura (do opisu w artykule, Rec. 4 - reprodukowalnosc):
  1. Dla kazdej z 3 klas osobno: estymator jadrowy gestosci (KDE, jadro gaussowskie)
     na oryginalnych 50 obserwacjach, w przestrzeni wybielonej pelna kowariancja klasy,
     szerokosc pasma wybrana 5-krotna walidacja krzyzowa (log-wiarygodnosc).
     Dzieki pracy w przestrzeni klasy zachowane sa korelacje cech (sprawdzane na koncu).
  2. Z kazdego KDE losujemy 316 667 / 316 667 / 316 666 punktow (razem 950 000).
  3. Szum: 50 000 punktow (5%) z rozkladu jednostajnego w prostopadloscianie
     rozpietym na min/max czesci czystej powiekszonym o 10% z kazdej strony, etykieta -1.
  4. Calosc tasowana; random_state=42.
Wynik: data/iris_1M_kde.csv  (kolumny jak w Iris + target)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KernelDensity

OUT = Path(__file__).resolve().parents[1] / "data" / "iris_1M_kde.csv"
SEED = 42
N_CLEAN, N_NOISE = 950_000, 50_000


def generate():
    rng = np.random.default_rng(SEED)
    iris = load_iris()
    X, y = iris.data, iris.target
    sizes = [N_CLEAN // 3 + (1 if i < N_CLEAN % 3 else 0) for i in range(3)]
    parts, labels, report = [], [], []
    for c, n in zip(range(3), sizes):
        Xc = X[y == c]
        mu = Xc.mean(0)
        L = np.linalg.cholesky(np.cov(Xc.T))          # wybielenie pelna kowariancja klasy
        Z = np.linalg.solve(L, (Xc - mu).T).T          # -> izotropowe jadro nie psuje korelacji
        gs = GridSearchCV(KernelDensity(kernel="gaussian"),
                          {"bandwidth": np.linspace(0.1, 1.5, 29)}, cv=5).fit(Z)
        kde = gs.best_estimator_
        S = kde.sample(n, random_state=SEED + c) @ L.T + mu
        parts.append(S)
        labels.append(np.full(n, c))
        report.append((iris.target_names[c], kde.bandwidth,
                       np.round(np.corrcoef(Xc.T)[0, 1], 2), np.round(np.corrcoef(S.T)[0, 1], 2)))
    Xc = np.vstack(parts)
    lo, hi = Xc.min(0), Xc.max(0)
    pad = 0.1 * (hi - lo)
    Xn = rng.uniform(lo - pad, hi + pad, size=(N_NOISE, 4))
    Xall = np.vstack([Xc, Xn])
    yall = np.concatenate(labels + [-np.ones(N_NOISE, int)])
    idx = rng.permutation(len(Xall))
    cols = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    df = pd.DataFrame(Xall[idx], columns=cols)
    df["target"] = yall[idx]
    return df, report


if __name__ == "__main__":
    df, rep = generate()
    df.to_csv(OUT, index=False)
    print("klasa       pasmo   korelacja(dl.-szer. dzialki): oryginal -> KDE")
    for name, bw, r0, r1 in rep:
        print(f"{name:11s} {bw:5.2f}   {r0:+.2f} -> {r1:+.2f}")
    print(df["target"].value_counts().sort_index().to_string())
    print("zapisano:", OUT)
