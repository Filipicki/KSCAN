from __future__ import annotations

import threading
import time

INTERVAL = 60
_state = {"what": "start", "since": time.perf_counter()}
_lock = threading.Lock()
_started = False


def status(what: str) -> None:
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
    global _started, INTERVAL
    if _started:
        return
    INTERVAL = interval
    threading.Thread(target=_loop, daemon=True).start()
    _started = True
