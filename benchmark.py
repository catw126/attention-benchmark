import time
import tracemalloc
import csv
import numpy as np
from attention import attention, windowed_attention_fast

WINDOW = 64
LENGTHS = [128, 256, 512, 1024, 2048, 4096]
D = 32
REPEATS = 5

def make_inputs(n, d, seed = 0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, d)), #Q
            rng.standard_normal((n, d)), #K
            rng.standard_normal((n,d))) #V

def median_time(fn, *args): #find median runtime for a function argument
    fn(*args)
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - start)
    return float(np.median(times))

def peak_memory(fn, *args):
    tracemalloc.start()
    fn(*args)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak

if __name__ == "__main__":
    rows = []
    for n in LENGTHS:
        Q, K, V = make_inputs(n, D)
        for name, fn, args in [
            ("full", attention, (Q, K, V)),
            ("windowed", windowed_attention_fast, (Q, K, V, WINDOW)),
        ]:
            t = median_time(fn, *args)
            m = peak_memory(fn, *args)
            rows.append({"method": name, "n": n, "seconds": t, "peak_bytes": m})
            print(f"{name:9s} n={n:5d}  time={t:.5f}s  peak={m/1e6:.2f} MB")

    with open("results.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "n", "seconds", "peak_bytes"])
        writer.writeheader()
        writer.writerows(rows)
    print("saved results.csv")