import numpy as np
from benchmark import make_inputs
from attention import attention, windowed_attention_fast

n, d, = 1024, 32
Q, K, V = make_inputs(n, d)

full = attention(Q, K, V)
v_scale = np.abs(V).mean()        
full_scale = np.abs(full).mean()


print(f"Shape: {full.shape}")
print(f"Mean |V|: {v_scale:.4f}")
print(f"Mean |full output|: {full_scale:.4f}")
print()
print(f"{'window':>6}  {'mean err':>10}  {'max err':>9}  {'err/|V|':>8}")

print("window    mean error max error    relative")

for w in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1023]: #at 1023 is essentially just full attention
    diff = np.abs(windowed_attention_fast(Q, K, V, w) - full)
    print(f"{w:>6}  {diff.mean():>10.6f}  {diff.max():>9.6f}  {diff.mean() / v_scale:>8.3f}")