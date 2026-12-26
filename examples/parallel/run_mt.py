"""
Run script for multithreaded parallel example
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

import pandas as pd
from parallel_mt import ParallelThreaded  # ty:ignore[import-not-found]

import neworder

# neworder.verbose()


def sync() -> None:
    """Optionally add code here to run before the barrier is crossed"""
    pass


def run_thread(index: int, lock: Lock, barrier: Barrier) -> None:
    indices = list(range(index * N_PEOPLE // N_THREADS, (index + 1) * N_PEOPLE // N_THREADS))
    try:
        m = ParallelThreaded(pop, indices, lock, barrier)
        if not neworder.run(m):
            raise RuntimeError(f"model {index} failed")
    except Exception:
        barrier.abort()  # otherwise the other threads would wait forever
        raise


N_THREADS = 8
N_PEOPLE = 100
pop = pd.DataFrame(index=range(N_PEOPLE), data={"state": 0.0})

# threading primitives
lock = Lock()
barrier = Barrier(N_THREADS, action=sync)


neworder.log(
    f"neworder FT: {neworder.freethreaded()}, python FT: {not sys._is_gil_enabled()}",
    sys.version,
)

t = time.perf_counter()
# every thread must be running to cross the barrier, and the default pool size depends on the CPUs available
with ThreadPoolExecutor(max_workers=N_THREADS) as executor:
    futures = [executor.submit(run_thread, i, lock, barrier) for i in range(N_THREADS)]
    results = [f.result() for f in futures]
neworder.log(f"Execution time: {time.perf_counter() - t:.3f}s, (total CPU time ~ 10s)")

# This should output N_THREADS unique values, with (approximately) even counts
print(pop.value_counts())
