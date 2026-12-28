"""Try to reproduce the three discrepant printed entries under plausible implementation slips (diagnostic only)."""
import numpy as np
from xcalc import crossings, X_A
ks = [1, 4, 8, 16, 24, 32]
printed = {(0.04, 0.9): ['1.01', '1.03', '1.09', '1.26', '1.55', '2.00'], (0.07, 0.9): ['1.01', '1.03', '1.07', '1.20', '1.40', '1.72'],
           (0.04, 0.8): ['1.00', '1.02', '1.05', '1.13', '1.24', '1.39'], (0.04, 0.95): ['1.01', '1.07', '1.21', '1.71', '2.62', 'none'],
           (0.04, 0.5): ['1.00', '1.02', '1.04', '1.08', '1.13', '1.19'], (0.04, 0.0): ['1.00', '1.02', '1.03', '1.07', '1.11', '1.15']}
def variants(beta, b1, r, ngrid):
    xs = r - 1; eb = 1 - beta
    out = {}
    for name, w in [('lin%d' % ngrid, np.linspace(0, np.pi, ngrid + 2)[1:-1])]:
        m, k = crossings(w, beta, b1, r)
        real = np.abs(m.imag) < 1e-9 * (1 + np.abs(m.real))
        x = (1 - m.real) / eb / xs
        base = (m.real >= 0) & (m.real < 1) & (k.real > 0) & (k.real < 2 * (1 + b1))
        out['exact-filter'] = np.where(real & base, x, -np.inf).max()
        out['complex-roots-kept'] = np.where(base, x, -np.inf).max()
    return out
for (tau, b1), pr in printed.items():
    r = 0.1 / tau
    print('tau_t=%.2f beta1=%.2f' % (tau, b1))
    for kk, p in zip(ks, pr):
        beta = 0.996 ** kk
        ex = X_A(beta, b1, r)['X'] / (r - 1)
        row = []
        for n in [1000, 5000, 20000, 200000]:
            v = variants(beta, b1, r, n)
            row.append('n=%d: %.4f / %.4f' % (n, v['exact-filter'], v['complex-roots-kept']))
        print('   k=%2d printed %5s exact %.5f | coarse linear grids (filtered / complex roots kept): %s' % (kk, p, ex, ' ; '.join(row)))
