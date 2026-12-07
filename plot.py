import csv
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

data = defaultdict(lambda: {"n": [], "seconds": [], "peak_bytes": []})

with open("results.csv") as f:
    for row in csv.DictReader(f):
        entry = data[row["method"]]
        entry["n"].append(int(row["n"]))
        entry["seconds"].append(float(row["seconds"]))
        entry["peak_bytes"].append(int(row["peak_bytes"]))

for method, entry in data.items():
    print(method, entry["n"])

def slope(x, y): #y = c*x^k, since our time grows by 4x when we double the input
    k, _ = np.polyfit(np.log(x), np.log(y), 1) #straight line for log(y) by log(x)
    return k

for method, entry in data.items():
    t_slope = slope(entry["n"], entry["seconds"])
    m_slope = slope(entry["n"], entry["peak_bytes"])
    print(f"{method:9s} time slope = {t_slope:.2f}   memory slope = {m_slope:.2f}")

fig, (ax_time, ax_mem) = plt.subplots(1, 2, figsize = (11, 4.5))

for method, entry in data.items():
    ax_time.loglog(entry["n"], entry["seconds"], "o-", label = method)
    ax_mem.loglog(entry["n"], np.array(entry["peak_bytes"])/1e6, "o-", label = method)

    ax_time.set_title("Runtime vs Sequence Length")
    ax_time.set_xlabel("Sequence Length")
    ax_time.set_ylabel("Runtime (s)")

    ax_mem.set_title("Peak memory vs Sequence Length")
    ax_mem.set_xlabel("Sequence Length")
    ax_mem.set_ylabel("Peak Memory (MB)")

    lengths = [128, 256, 512, 1024, 2048, 4096]
    for ax in (ax_time, ax_mem):
        ax.set_xticks(lengths)
        ax.set_xticklabels([str(n) for n in lengths])
        ax.minorticks_off()
        ax.legend()
        ax.grid(True, which="both", alpha = 0.3)

    plt.tight_layout()
    plt.savefig("scaling.png", dpi = 150)
    print("saved scaling.png")