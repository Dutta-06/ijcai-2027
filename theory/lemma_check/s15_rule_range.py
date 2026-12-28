"""Aside: range of the rule m=0.9^k, beta=0.996^k (beta1=0.9, tau_t=0.04) -- brute force 'stable for every gain in (0,2mu)'.
Relevant to the second (high-gain) band: for k>39.9, r=2.5 exceeds R(beta,0.9) and m=0 is no longer stable for every gain."""
import numpy as np
from common import specrad
from xcalc import X_A
r = 2.5; b1 = 0.9; mu = 19.0
def R(beta, b1):
    return (1 + beta * b1) * (1 + beta) * (1 - b1) / (2 * (1 + b1) * (1 - beta) * (1 - beta * b1))
g = np.unique(np.concatenate([np.geomspace(1e-4, 38 * (1 - 1e-10), 3000), np.linspace(1e-4, 38 * (1 - 1e-10), 3000)]))
def lowband_X(beta):
    """largest x of the low-frequency band only: first loss of stability when m decreases from 1 is not what we want;
    instead scan m upward from 0.02 (above the high-gain sliver) for the first m with an unstable gain"""
    ms = np.linspace(0.0, 0.999, 500)
    M, G = np.meshgrid(ms, g[::6], indexing='ij')
    un = (specrad(beta, M, b1, G, r) >= 1).any(1)
    return ms, un
for k in [32, 36, 38, 39, 40, 41, 42, 44, 48, 56, 64]:
    beta = 0.996 ** k; m = 0.9 ** k; eb = 1 - beta
    rho = specrad(beta, m, b1, g, r)
    ms, un = lowband_X(beta)
    # stable window(s) in m
    st = ~un
    win = 'none'
    if st.any():
        i0 = np.argmax(st); i1 = len(st) - 1 - np.argmax(st[::-1])
        win = 'm in [%.3f, %.3f]' % (ms[i0], ms[i1])
    print('k=%2d beta=%.5f R=%.3f %s | rule m=%.5f x/x*=%.3f : %s (max rho=%.5f at g=%.2f) | m=0 unstable for some gain: %s | m stable for every gain: %s' % (
        k, beta, R(beta, b1), 'r<R' if r < R(beta, b1) else 'r>R', m, (1 - m) / eb / 1.5,
        'stable for every gain' if rho.max() < 1 else 'UNSTABLE for g in %.2f..%.2f' % (g[rho >= 1].min(), g[rho >= 1].max()), rho.max(), g[rho.argmax()], un[0], win))
