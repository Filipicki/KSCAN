# -*- coding: utf-8 -*-
"""
Podzial danych z zachowaniem proporcji klas (Rec. 4: jasny protokol strojenie / walidacja / test).

Kazda klasa (takze szum, etykieta -1) jest dzielona OSOBNO, w tych samych proporcjach,
na rozlaczne czesci. Dzieki temu w czesci strojacej, walidacyjnej i testowej sa wszystkie
klasy, a ich udzialy (i udzial szumu) sa takie same jak w calym zbiorze.
Liczebnosci kazdej czesci i klasy zapisujemy do pliku (tabela do artykulu).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _alloc(counts: np.ndarray, total: int) -> np.ndarray:
    """Rozdziela `total` miejsc na klasy proporcjonalnie (metoda najwiekszych reszt),
    co najmniej 1 na klase, jesli klasa w ogole ma punkty."""
    counts = np.asarray(counts, dtype=float)
    total = int(min(total, counts.sum()))
    q = counts / counts.sum() * total
    a = np.floor(q).astype(int)
    a = np.maximum(a, (counts > 0).astype(int))
    a = np.minimum(a, counts.astype(int))
    while a.sum() > total:                       # za duzo przez minimum 1 -> zabierz z klas, ktore maja > 1
        cand = np.where(a > 1, a - q, -np.inf)
        a[int(np.argmax(cand))] -= 1
    rest = q - a
    while a.sum() < total:                       # najwieksze reszty
        i = int(np.argmax(np.where(a < counts, rest, -np.inf)))
        a[i] += 1
        rest[i] = -np.inf
    return a


def stratified_parts(y, sizes, seed):
    """Rozlaczne czesci o zadanych rozmiarach, kazda z tymi samymi proporcjami klas.
    Zwraca liste tablic indeksow (w kolejnosci `sizes`) + indeksy pozostale (pula)."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    per_class = {c: rng.permutation(np.flatnonzero(y == c)) for c in classes}
    used = {c: 0 for c in classes}
    parts = []
    for size in sizes:
        avail = np.array([len(per_class[c]) - used[c] for c in classes])
        take = _alloc(avail, size)
        idx = []
        for c, t in zip(classes, take):
            idx.append(per_class[c][used[c]:used[c] + t])
            used[c] += t
        parts.append(rng.permutation(np.concatenate(idx)))
    rest = np.concatenate([per_class[c][used[c]:] for c in classes])
    return parts, rest


def stratified_sample(y, idx_pool, size, seed):
    """Losowa probka z puli `idx_pool` o rozmiarze `size` z zachowaniem proporcji klas."""
    y = np.asarray(y)
    if size >= len(idx_pool):
        return np.random.default_rng(seed).permutation(idx_pool)
    (part,), _ = stratified_parts(y[idx_pool], [size], seed)
    return idx_pool[part]


def class_table(name, parts: dict, y) -> pd.DataFrame:
    """Liczebnosci klas w kazdej czesci (do tabeli w artykule)."""
    y = np.asarray(y)
    rows = []
    for part, idx in parts.items():
        cl, cnt = np.unique(y[idx], return_counts=True)
        for c, n in zip(cl, cnt):
            rows.append(dict(dataset=name, part=part, cls=int(c), n=int(n),
                             share=round(100 * n / len(idx), 3)))
    return pd.DataFrame(rows)
