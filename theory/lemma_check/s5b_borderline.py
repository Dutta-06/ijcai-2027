"""Borderline / differing table entries: high precision, third independent method.
For fixed (beta, beta1, r) and a given x, decide 'stable for every gain in (0,2mu)' by a dense gain scan of the
exact quartic roots (mpmath) near the worst gain, plus a double-precision scan of the 4x4 map elsewhere."""
import numpy as np, mpmath as mp
from common import specrad
from xcalc import X_A, X_B
mp.mp.dps = 40

def rho_mp(beta, m, beta1, g, r):
    beta, m, beta1, g, r = [mp.mpf(v) for v in (beta, m, beta1, g, r)]
    # 4x4 map built from the update equations, eigenvalues in 40 digits
    hrow = [beta1, 1 - beta1, -(1 - beta1) * r, (1 - beta1) * r]
    urow = [-g * v for v in hrow]; urow[1] += 1
    vrow = [(1 - beta) * v for v in urow]; vrow[2] += beta
    crow = [0, 0, 1 - m, m]
    E = mp.eig(mp.matrix([hrow, urow, vrow, crow]), left=False, right=False)
    return max(abs(e) for e in E)

def worst_rho(beta, beta1, r, x, gs):
    m = 1 - x * (1 - beta)
    return max((rho_mp(beta, m, beta1, g, r), g) for g in gs)

cases = [(0.04, 0.9, 1, 1.005), (0.07, 0.9, 1, 1.005), (0.07, 0.9, 4, 1.025)]
for tau, b1, kk, thr in cases:
    r = mp.mpf('0.1') / mp.mpf(str(tau)); xs = r - 1; beta = mp.mpf('0.996') ** kk
    a = X_A(float(beta), b1, float(r)); b = X_B(float(beta), b1, float(r))
    print('tau=%.2f beta1=%.2f k=%d :  A X/x*=%.8f  B X/x*=%.8f  worst g=%.6f  (printed value needs >= %.3f)' % (tau, b1, kk, a['X'] / float(xs), b['X'] / float(xs), a['g'], thr))
    g0 = a['g']
    gs_fine = [mp.mpf(g0) * (1 + mp.mpf(d) / 2000) for d in range(-400, 401)]       # +-20% around worst gain
    for ratio in [thr, a['X'] / float(xs) * (1 + 2e-5), a['X'] / float(xs) * (1 - 2e-5)]:
        x = mp.mpf(ratio) * xs
        rho, g = worst_rho(beta, mp.mpf(str(b1)), r, x, gs_fine)
        # global double-precision scan over all gains
        mu = (1 + b1) / (1 - b1)
        gg = np.unique(np.concatenate([np.geomspace(1e-5, 2 * mu * (1 - 1e-12), 20000), np.linspace(1e-5, 2 * mu * (1 - 1e-12), 20000)]))
        rr = specrad(float(beta), float(1 - x * (1 - beta)), b1, gg, float(r))
        print('    x/x*=%.7f : max rho near worst gain (40 digits) = 1 %+.3e at g=%.5f ; global double scan max rho-1 = %+.3e at g=%.5f -> %s' % (
            ratio, float(rho - 1), float(g), rr.max() - 1, gg[rr.argmax()], 'STABLE for every gain' if rho < 1 and rr.max() < 1 else 'UNSTABLE for some gain'))
