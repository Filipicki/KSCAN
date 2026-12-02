# -*- coding: utf-8 -*-
"""
Wskaznik postepu dla dlugich obliczen.

Co INTERVAL sekund wypisuje linijke:
  [12:34:56] licze: iris1M / OPTICS - strojenie 3/6 | ten krok trwa 4.2 min | CPU w ostatniej minucie: 58 s

* "licze: ..."  - co dokladnie jest teraz liczone,
* "CPU ..."     - ile sekund pracy procesora zuzyl program od poprzedniej linijki
                  (suma wszystkich rdzeni). Jesli przez kilka linijek pod rzad jest ~0 s,
                  program stoi (np. okno PowerShell wstrzymane kliknieciem - nacisnij Enter).
"""
from __future__ import annotations

import threading
import time

INTERVAL = 60
_state = {"what": "start", "since": time.perf_counter()}
_lock = threading.Lock()
_started = False


def status(what: str) -> None:
    """Ustaw opis biezacego kroku (wywolywac przed kazdym dluzszym obliczeniem)."""
    with _lock:
        _state["what"] = what
        _state["since"] = time.perf_counter()


def _loop() -> None:
    last_cpu = time.process_time()
    while True:
        time.sleep(INTERVAL)
        cpu = time.process_time()
        with _lock:
            what, since = _state["what"], _state["since"]
        mins = (time.perf_counter() - since) / 60
        print(f"    [{time.strftime('%H:%M:%S')}] licze: {what} | ten krok trwa {mins:.1f} min | "
              f"CPU w ostatniej minucie: {cpu - last_cpu:.0f} s", flush=True)
        last_cpu = cpu


def start(interval: int = 60) -> None:
    """Uruchom wskaznik (raz na program)."""
    global _started, INTERVAL
    if _started:
        return
    INTERVAL = interval
    threading.Thread(target=_loop, daemon=True).start()
    _started = True
