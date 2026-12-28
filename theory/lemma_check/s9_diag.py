"""Diagnostics on the three table entries that differ, and analytic threshold for m=0."""
import numpy as np
from xcalc import crossings, X_A
from common import specrad
for tau, b1, kk in [(0.04, 0.9, 1), (0.07, 0.9, 1), (0.07, 0.9, 4), (0.04, 0.9, 4)]:
    r = 0.1 / tau; xs = r - 1; beta = 0.996 ** kk; eb = 1 - beta
    w = np.concatenate([np.linspace(1e-6, np.pi - 1e-6, 2000001), np.geomspace(1e-7, 1, 400001)])
    m, k = crossings(w, beta, b1, r)
    real = np.abs(m.imag) < 1e-9 * (1 + np.abs(m.real))
    x = (1 - m.real) / eb / xs
    def mx(mask):
        if not mask.any(): return 'none'
        xx = np.where(mask, x, -np.inf); i = np.unravel_index(xx.argmax(), xx.shape)
        return '%.6f (w=%.5f,k=%.4g,m=%.5f)' % (xx[i], np.broadcast_to(w, xx.shape)[i], k.real[i], m.real[i])
    print('tau=%.2f k=%d beta1=%.1f: valid(0<=m<1, 0<k<2(1+b1)): %s' % (tau, kk, b1, mx(real & (m.real >= 0) & (m.real < 1) & (k.real > 0) & (k.real < 2 * (1 + b1)))))
    print('      k>0 only, 0<=m<1: %s | any k, 0<=m<1: %s | k>0, m<1 (m may be negative): %s' % (
        mx(real & (m.real >= 0) & (m.real < 1) & (k.real > 0)), mx(real & (m.real >= 0) & (m.real < 1)), mx(real & (m.real < 1) & (k.real > 0))))
    # sensitivity: what gain range / r would give the printed value?
    print('      leading-order formula: %.6f ; (iii)+(iv) bound maximised with w^2=eb^2 x: n/a ; X/x* for r+-1%%: %.6f %.6f' % (
        1 / (beta - r * (eb / (2 * (1 - b1))) ** 2), X_A(beta, b1, r * 1.01)['X'] / (r * 1.01 - 1), X_A(beta, b1, r * 0.99)['X'] / (r * 0.99 - 1)))

# analytic threshold for m=0: stable for every gain in (0,2mu) iff r < R(beta,beta1)
def R(beta, b1):
    return (1 + beta * b1) * (1 + beta) * (1 - b1) / (2 * (1 + b1) * (1 - beta) * (1 - beta * b1))
def m0_all_stable(beta, b1, r, ng=3000):
    mu = (1 + b1) / (1 - b1)
    g = np.unique(np.concatenate([np.geomspace(1e-4, 2 * mu * (1 - 1e-10), ng), np.linspace(1e-4, 2 * mu * (1 - 1e-10), ng)]))
    rho = specrad(beta, 0.0, b1, g, r)
    return rho.max() < 1, g[rho.argmax()], rho.max(), g[rho >= 1]
print('\nm=0: conjectured exact criterion r < R = (1+beta b1)(1+beta)(1-b1)/(2(1+b1)(1-beta)(1-beta b1)); test against brute force')
rng = np.random.default_rng(3); mism = 0; n = 0
for _ in range(400):
    beta = rng.uniform(0.3, 0.995); b1 = rng.choice([0.0, rng.uniform(0, 0.97)]); r = rng.uniform(1.05, 6)
    Rv = R(beta, b1)
    if abs(r / Rv - 1) < 2e-3: continue
    ok = m0_all_stable(beta, b1, r, ng=800)[0]; n += 1
    if ok != (r < Rv): mism += 1; print('   mismatch: beta=%.4f b1=%.4f r=%.4f R=%.4f brute-force all-stable=%s' % (beta, b1, r, Rv, ok))
print('   random tests %d, mismatches %d' % (n, mism))
print('   R(0.88, 0.9)=%.4f -> the m=0 claim (beta>=0.88, beta1<=0.9) needs r<%.3f, i.e. tau_t>%.4f for tau_s=0.1' % (R(0.88, 0.9), R(0.88, 0.9), 0.1 / R(0.88, 0.9)))
print('   R(0.996^32, 0.9)=%.4f ; R(0.996^24, 0.95)=%.4f ; R(0.996^32, 0.95)=%.4f (r=2.5 exceeds it -> none)' % (R(0.996 ** 32, 0.9), R(0.996 ** 24, 0.95), R(0.996 ** 32, 0.95)))
for (beta, b1, r) in [(0.88, 0.9, 4.0), (0.88, 0.9, 6.0), (0.90, 0.9, 5.0), (0.88, 0.8, 5.0)]:
    ok, gw, rh, gun = m0_all_stable(beta, b1, r)
    print('   counterexample candidate beta=%.2f beta1=%.1f r=%.1f (tau_t=%.4f): R=%.3f ; m=0 all gains stable: %s ; unstable gains %s ; max rho=%.5f at g=%.2f' % (
        beta, b1, r, 0.1 / r, R(beta, b1), ok, ('%.3f..%.3f' % (gun.min(), gun.max())) if len(gun) else '-', rh, gw))
