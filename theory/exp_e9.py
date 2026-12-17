# E9: is the E5 degradation at tau_t=0.04 (beta=0.999, 1-m in {0.002, 0.001}) an instability or a stable biased state?
# Track H_mean and centre spread over 60000 steps in 6 chunks (continuing training via repeated calls is not possible
# with this train(); so run increasing horizons with the same seed - same trajectory prefix).
import numpy as np, jax.numpy as jnp
from toy2 import *
mus = make_mus(0.25); jm = jnp.asarray(mus)
for om in (0.004, 0.002, 0.001):
    row = []
    for T in (5000, 10000, 20000, 40000, 60000):
        pt, c, tr = train(0.04, 0.04, 0.0, 1 - om, 0.999, 1e-3, 0.0, 0.4, 0.8, 0, jm, T)
        r = evaluate(pt, c, 0.04, mus); row.append(f"T={T}: Hm={r['Hmean']:.2f} top={r['top_share']:.2f}")
    print(f"1-m={om} (gamma-based critical 0.00164): " + " | ".join(row), flush=True)
