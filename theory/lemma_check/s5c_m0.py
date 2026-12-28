"""Item 5c: is m=0 stable for every gain 0<g<2mu when beta1<=0.9 and beta>=0.88 ?  (brute-force eigenvalues of the 4x4 map)
Also: for which r does it fail, and what is the critical beta for each (beta1, r)."""
import numpy as np, time
from common import specrad
t0 = time.time()
betas = np.unique(np.concatenate([np.linspace(0.88, 0.9999, 49), 0.996 ** np.array([1, 4, 8, 16, 24, 32.0]), [0.88, 0.8796, 0.999, 0.9999]]))
b1s = [0.0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9]
total = 0
for tau in [0.03, 0.04, 0.07]:
    r = 0.1 / tau
    for b1 in b1s:
        mu = (1 + b1) / (1 - b1)
        g = np.unique(np.concatenate([np.geomspace(1e-5, 2 * mu * (1 - 1e-10), 900), np.linspace(1e-5, 2 * mu * (1 - 1e-10), 600)]))
        B, G = np.meshgrid(betas, g, indexing='ij')
        rho = specrad(B, 0.0, b1, G, r); total += rho.size
        worst = rho.max(1)
        bad = worst >= 1
        msg = 'ALL STABLE (max rho = %.6f at beta=%.4f)' % (worst.max(), betas[worst.argmax()])
        if bad.any():
            i = np.where(bad)[0]
            gb = g[rho[i[0]] >= 1]
            msg = 'UNSTABLE for beta in {%s}; at beta=%.4f gains %.3f..%.3f' % (', '.join('%.4f' % betas[j] for j in i), betas[i[0]], gb.min(), gb.max())
        print('tau_t=%.2f r=%.4f beta1=%.2f : beta in [0.8796, 0.9999] (%d values), %d gains in (0,%.1f): %s' % (tau, r, b1, len(betas), len(g), 2 * mu, msg))
print('eigenvalue problems:', total, ' time %.1fs' % (time.time() - t0))

# critical beta below which m=0 is unstable for some admissible gain (bisection on beta with a gain scan)
def m0_all_stable(beta, b1, r, ng=1200):
    mu = (1 + b1) / (1 - b1)
    g = np.unique(np.concatenate([np.geomspace(1e-4, 2 * mu * (1 - 1e-10), ng), np.linspace(1e-4, 2 * mu * (1 - 1e-10), ng)]))
    rho = specrad(beta, 0.0, b1, g, r)
    return rho.max() < 1, g[rho.argmax()], rho.max()
print('\ncritical beta_c(beta1, r): m=0 stable for every admissible gain iff beta > beta_c (bisection, monotonicity assumed and spot-checked)')
for tau in [0.03, 0.04, 0.07]:
    r = 0.1 / tau
    row = []
    for b1 in [0.0, 0.5, 0.8, 0.9, 0.95]:
        lo, hi = 0.01, 0.9999
        if not m0_all_stable(hi, b1, r)[0]:
            row.append('b1=%.2f: unstable even at 0.9999' % b1); continue
        if m0_all_stable(lo, b1, r)[0]:
            row.append('b1=%.2f: <0.01' % b1); continue
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            if m0_all_stable(mid, b1, r)[0]: hi = mid
            else: lo = mid
        ok, gw, rh = m0_all_stable(lo, b1, r)
        row.append('b1=%.2f: %.5f (g~%.2f)' % (b1, hi, gw))
    print('  tau_t=%.2f (r=%.3f): ' % (tau, r) + ' | '.join(row))
# monotonicity spot check: scan beta from 0.3 to 0.9999 for beta1=0.9, r=2.5
for b1, r in [(0.9, 2.5), (0.9, 10 / 3), (0.95, 2.5), (0.0, 2.5)]:
    bs = np.linspace(0.30, 0.9999, 141)
    flags = np.array([m0_all_stable(b, b1, r, ng=500)[0] for b in bs])
    sw = np.where(flags[1:] != flags[:-1])[0]
    print('  monotonicity: beta1=%.2f r=%.3f: stable-for-all-gains switches at beta ~ %s (number of switches %d)' % (b1, r, ['%.4f' % bs[i + 1] for i in sw], len(sw)))
print('time %.1fs' % (time.time() - t0))
