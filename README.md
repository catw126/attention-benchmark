# Attention Benchmark

Scaled dot-product attention implemented from scratch in NumPy, with a windowed
variant. The project measures how runtime and memory scale with sequence length,
and how much the windowed approximation changes the output.

## How to run

    pip install numpy matplotlib pytest
    pytest -v                 # correctness tests
    python benchmark.py       # writes results.csv
    python plot.py            # prints slopes, writes scaling.png
    python error.py           # error table by window size

## Results

Environment: macOS 26.7.3, Python 3.9.6, NumPy 2.0.2, MacBook Air (13-inch, M4, 2025)
Inputs: random normal, d = 32, fixed seed.

**Runtime and peak memory** (median of 5 runs after one warm-up call)

| n | full time (s) | windowed time (s) | full peak (MB) | windowed peak (MB) |
|---:|---:|---:|---:|---:|
| 128  | 0.00023 | 0.00117 | 0.59 | 0.04 |
| 256  | 0.00082 | 0.00232 | 2.17 | 0.07 |
| 512  | 0.00347 | 0.00476 | 8.46 | 0.14 |
| 1024 | 0.01420 | 0.00955 | 33.63 | 0.27 |
| 2048 | 0.05744 | 0.01911 | 134.30 | 0.53 |
| 4096 | 0.23155 | 0.03874 | 536.97 | 1.06 |

At n = 4096, windowed is about 6× faster (0.0387 s vs 0.232 s).

**Scaling exponents** (log-log fit over all six lengths)

| method   | time slope | memory slope |
|----------|-----------:|-------------:|
| full     | 2.01       | 1.97         |
| windowed | 1.01       | 0.95         |

![scaling](scaling.png)

**Approximation error** (n = 1024, d = 32, random normal inputs with mean |V| = 0.798).
Error is the absolute difference from full attention, averaged over all entries.
Max error is the largest absolute difference in any single entry.
The last column divides the mean error by mean |V|.

| window | mean error | max error | error / mean \|V\| |
|-------:|-----------:|----------:|-------------------:|
| 1      | 0.550436   | 3.355890  | 0.690 |
| 2      | 0.457492   | 2.558393  | 0.573 |
| 4      | 0.362403   | 2.211095  | 0.454 |
| 8      | 0.277669   | 1.836059  | 0.348 |
| 16     | 0.208645   | 1.380110  | 0.261 |
| 32     | 0.151661   | 1.199781  | 0.190 |
| 64     | 0.105837   | 0.703206  | 0.133 |
| 128    | 0.073168   | 0.540748  | 0.092 |
| 256    | 0.046718   | 0.435769  | 0.059 |
| 512    | 0.023263   | 0.254240  | 0.029 |
| 1023   | 0.000000   | 0.000000  | 0.000 |

## Tradeoffs

Windowed attention trades exactness for scaling. Its memory and time grow roughly linearly (slopes 1.01 and 0.95) with sequence length, so at n = 4096 it uses about 1.1 MB where full attention uses about 537 MB. The cost is that each token only sees keys within its window. On random inputs, the error is about 13% of the typical value size at window 64, and about 3% at window 512. Whether that error is acceptable depends on the application, which this benchmark doesn't measure.

## Limitations

- Inputs are random, so attention is spread across all tokens. Trained models often
  concentrate attention locally, so the error on real data may be smaller. This is
  untested here.
- The windowed implementation is a Python loop. At small n it's slower than full
  attention because of interpreter overhead. The scaling trend is the meaningful
  signal, not the absolute times.
- Timings come from one machine and one run of the benchmark. Memory is measured
  with tracemalloc, which tracks Python-allocated memory, not total process memory.
- Window size 64 and d = 32 were fixed for timing. Other values weren't measured.
- NumPy printed overflow and invalid-value warnings during matmul on this machine. A finiteness check confirmed all windowed outputs were finite, so the results are unaffected. The cause was not investigated.