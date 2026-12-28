"""The 'none' entry (beta1=0.95, k=32, tau_t=0.04) and the structure of the unstable set in the (m, g) plane."""
import numpy as np
from common import specrad, eigs

def bands(flags, g):
    """list of (g_lo, g_hi) of consecutive True runs"""
    out = []; i = 0; n = len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]: j += 1
            out.append((g[i], g[j])); i = j + 1
        else: i += 1
    return out

def report(beta, b1, r, ms, ng=1500, label=''):
    mu = (1 + b1) / (1 - b1)
    g = np.unique(np.concatenate([np.geomspace(1e-4, 2 * mu * (1 - 1e-10), ng), np.linspace(1e-4, 2 * mu * (1 - 1e-10), ng)]))
    M, G = np.meshgrid(ms, g, indexing='ij')
    rho = specrad(beta, M, b1, G, r)
    un = rho >= 1
    print(label, 'beta=%.6f beta1=%.2f r=%.4f 2mu=%.1f ; x_max=1/eb=%.4f' % (beta, b1, r, 2 * mu, 1 / (1 - beta)))
    allm = un.any(1)
    print('   m values with some unstable gain: %d of %d ; m values stable for every gain: %s' % (allm.sum(), len(ms), np.round(ms[~allm], 4)[:12]))
    for i in range(0, len(ms), max(1, len(ms) // 16)):
        bs = bands(un[i], g)
        j = rho[i].argmax()
        ev = eigs(beta, ms[i], b1, g[j], r); zc = ev[np.abs(ev).argmax()]
        print('   m=%.4f (x/x*=%.3f): unstable gain bands %s ; max rho=%.4f at g=%.3f (angle %.3f rad)' % (
            ms[i], (1 - ms[i]) / (1 - beta) / (r - 1), ['%.3g-%.3g' % b for b in bs], rho[i].max(), g[j], abs(np.angle(zc))))
    return un, g

beta = 0.996 ** 32
ms = np.concatenate([np.linspace(0, 0.99, 100), [0.995, 0.999]])
un, g = report(beta, 0.95, 2.5, ms, label='[none entry]')
# finer m grid to make sure no narrow window of m is stable for every gain
ms2 = np.linspace(0, 0.9999, 1201)
mu = 39.0
g2 = np.unique(np.concatenate([np.geomspace(1e-3, 78 * (1 - 1e-10), 500), np.linspace(1e-3, 78 * (1 - 1e-10), 500)]))
M, G = np.meshgrid(ms2, g2, indexing='ij')
un2 = specrad(beta, M, 0.95, G, 2.5) >= 1
print('   fine grid (1201 m x %d g): m values stable for every gain: %d' % (len(g2), (~un2.any(1)).sum()))

# Contrast: beta slightly below the critical beta_c for beta1=0.9, r=2.5 (beta_c=0.85217): is 'no m stable for every gain' automatic?
print()
for bt in [0.850, 0.84, 0.80]:
    un, g = report(bt, 0.9, 2.5, np.concatenate([np.linspace(0, 0.98, 50), [0.99, 0.999]]), label='[below beta_c]')
