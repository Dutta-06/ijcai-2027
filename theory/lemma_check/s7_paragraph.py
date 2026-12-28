"""Item 6: numbers of the paragraph after 'The required ratio' (beta1=0.9, tau_t=0.04)."""
import numpy as np
from common import specrad
from xcalc import X_A
r = 0.1 / 0.04; xs = r - 1; b1 = 0.9; mu = (1 + b1) / (1 - b1)

def bands(flags, g):
    out = []; i = 0; n = len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]: j += 1
            out.append((i, j)); i = j + 1
        else: i += 1
    return out

def edge(beta, m, b1, r, glo, ghi):
    """bisection for a stability switch between glo and ghi"""
    slo = specrad(beta, m, b1, glo, r) < 1
    for _ in range(60):
        mid = 0.5 * (glo + ghi)
        if (specrad(beta, m, b1, mid, r) < 1) == slo: glo = mid
        else: ghi = mid
    return 0.5 * (glo + ghi)

def unstable_bands(beta, m, b1, r, n=4000):
    mu = (1 + b1) / (1 - b1)
    g = np.unique(np.concatenate([np.geomspace(1e-5, 2 * mu * (1 - 1e-12), n), np.linspace(1e-5, 2 * mu * (1 - 1e-12), n)]))
    un = specrad(beta, m, b1, g, r) >= 1
    res = []
    for i, j in bands(un, g):
        lo = edge(beta, m, b1, r, g[i - 1], g[i]) if i > 0 else 0.0
        hi = edge(beta, m, b1, r, g[j], g[j + 1]) if j + 1 < len(g) else 2 * mu
        res.append((lo, hi))
    return res

print('x/x* of the rules  (printed: m=0.9: 2.11 1.07 0.55 at k=8,16,32 | m=0.8: 2.15 1.11 | m=0.5: 5.37 2.77 | m=0.9^k: 8.74 5.35 at k=16,32)')
req = {}
for k in [8, 16, 32]:
    beta = 0.996 ** k; eb = 1 - beta
    req[k] = X_A(beta, b1, r)['X'] / xs
    row = ['m=0.9: %.4f' % (0.1 / eb / xs), 'm=0.8: %.4f' % (0.2 / eb / xs), 'm=0.5: %.4f' % (0.5 / eb / xs), 'm=0.9^k: %.4f' % ((1 - 0.9 ** k) / eb / xs)]
    print('  k=%2d beta=%.6f required X/x*=%.4f | ' % (k, beta, req[k]) + ' | '.join(row))
print('brute-force verdicts (unstable gain bands within (0, 2mu=38)):')
for k in [8, 16, 32]:
    beta = 0.996 ** k
    for name, m in [('m=0.9', 0.9), ('m=0.8', 0.8), ('m=0.5', 0.5), ('m=0.9^k', 0.9 ** k)]:
        ub = unstable_bands(beta, m, b1, r)
        x = (1 - m) / (1 - beta) / xs
        print('  k=%2d %-8s x/x*=%.3f (%s required %.3f): unstable gains %s' % (k, name, x, 'above' if x > req[k] else 'BELOW', req[k], ['%.4f..%.4f' % b for b in ub] if ub else 'none -> stable for every gain'))
# k=16 detail
beta = 0.996 ** 16
ub = unstable_bands(beta, 0.9, 0.9, r, n=8000)
print('k=16, m=0.9, beta1=0.9: unstable gain band(s):', ['%.5f..%.5f' % b for b in ub], ' [printed: between 0.13 and 18]')
for b1_ in [0.0]:
    g = np.unique(np.concatenate([np.geomspace(1e-6, 1.0, 6000), np.linspace(1e-6, 1.0, 6000)]))
    rho = specrad(beta, 0.9, b1_, g, r)
    g2 = np.linspace(1.0, 2 * (1 - 1e-12), 6000); rho2 = specrad(beta, 0.9, b1_, g2, r)
    print('k=16, m=0.9, beta1=0: max rho over g in (0,1]: %.6f at g=%.4f -> %s ; over g in (1,2): %.6f at g=%.4f' % (rho.max(), g[rho.argmax()], 'stable for every gain up to one' if rho.max() < 1 else 'UNSTABLE', rho2.max(), g2[rho2.argmax()]))
    print('      x=%.5f  x*/beta=%.5f  margin x/(x*/beta)=%.5f' % (0.1 / (1 - beta), xs / beta, 0.1 / (1 - beta) / (xs / beta)))
