"""5b on random parameters: route A (quadratic in m, 1-D in omega) vs route B (brute-force 2-D search with eigenvalues)."""
import numpy as np
from xcalc import X_A, X_B
def R(beta, b1):
    return (1 + beta * b1) * (1 + beta) * (1 - b1) / (2 * (1 + b1) * (1 - beta) * (1 - beta * b1))
rng = np.random.default_rng(77); worst = 0; n = 0; nR = 0
for t in range(60):
    beta = rng.uniform(0.6, 0.999); b1 = rng.choice([0.0, 0.5, 0.9, rng.uniform(0, 0.96)]); r = rng.uniform(1.05, 6)
    if r >= R(beta, b1): nR += 1; continue
    a = X_A(beta, b1, r, n=200001); b = X_B(beta, b1, r)
    d = abs(a['X'] - b['X']) / b['X']; worst = max(worst, d); n += 1
    if d > 1e-6 or b['unstable_at_m0'] or b['max_bands'] > 1:
        print('  beta=%.4f b1=%.3f r=%.3f: A=%.6f B=%.6f rel diff %.1e  g_A=%.4f g_B=%.4f bands=%d m0unst=%s' % (beta, b1, r, a['X'], b['X'], d, a['g'], b['g'], b['max_bands'], b['unstable_at_m0']))
print('random cases with r<R: %d (skipped r>=R: %d); max relative difference A vs B: %.2e' % (n, nR, worst))
