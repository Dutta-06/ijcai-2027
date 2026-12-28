"""Item (iii): whenever the map has an eigenvalue exp(j w), beta x = r Gamma - 1.
Approach A: bisection on m (no formula from the text used to locate the crossing).
Approach B: pick w, solve Im(D conj N)=0 for m, k=-D/N, then verify with the 4x4 map."""
import numpy as np
from common import specrad, eigs, quartic_coeffs
rng = np.random.default_rng(2024)

def Gamma(w, g, beta1):
    mu = (1 + beta1) / (1 - beta1); chi = 1 - np.cos(w)
    return (1 - (mu - 1) * chi / g) / ((1 - mu * chi / g) ** 2 + chi * (2 - chi) / g ** 2)

# ---------- Approach A ----------
N = 6000
beta = np.where(rng.random(N) < 0.3, 1 - 10 ** rng.uniform(-3, -0.5, N), rng.uniform(0.05, 0.999, N))
beta1 = np.where(rng.random(N) < 0.25, 0.0, rng.uniform(0, 0.97, N))
r = rng.uniform(1.05, 6, N)
mu = (1 + beta1) / (1 - beta1)
g = np.where(rng.random(N) < 0.5, 10 ** rng.uniform(-3, 0, N), rng.uniform(0, 1, N) * 2 * mu)
g = np.where(rng.random(N) < 0.1, 2 * mu * rng.uniform(1.0, 1.5, N), g)      # some gains above 2mu too
lo = np.zeros(N); hi = np.full(N, 1 - 1e-9)
slo = specrad(beta, lo, beta1, g, r) < 1; shi = specrad(beta, hi, beta1, g, r) < 1
use = slo & ~shi
print('A: draws', N, ' stable at m=0 and unstable at m->1:', use.sum(), '| unstable at m=0:', (~slo).sum(), '| stable at m->1:', shi.sum())
beta, beta1, r, g, lo, hi = [v[use] for v in (beta, beta1, r, g, lo, hi)]
for _ in range(60):
    mid = 0.5 * (lo + hi)
    s = specrad(beta, mid, beta1, g, r) < 1
    lo = np.where(s, mid, lo); hi = np.where(s, hi, mid)
mc = 0.5 * (lo + hi)
ev = eigs(beta, mc, beta1, g, r)
j = np.argmin(np.abs(np.abs(ev) - 1), axis=1)
zc = ev[np.arange(len(mc)), j]
w = np.abs(np.angle(zc))
x = (1 - mc) / (1 - beta)
lhs = beta * x; rhs = r * Gamma(w, g, beta1) - 1
rel = np.abs(lhs - rhs) / np.maximum(1e-12, np.abs(lhs))
realcross = (np.abs(zc.imag) < 1e-6)
print('   real-axis crossings: values of z:', np.unique(np.round(zc[realcross].real, 6)), ' all have g>2mu:', bool(np.all(g[realcross] > 2 * (1 + beta1[realcross]) / (1 - beta1[realcross]))), ' ; number of complex crossings with g>2mu:', int(((g > 2 * (1 + beta1) / (1 - beta1)) & ~realcross).sum()))
print('   crossings on the real axis:', realcross.sum(), ' ; | |z|-1 | max:', np.abs(np.abs(zc) - 1).max())
okm = ~realcross
print('   relation beta x = r Gamma - 1: max rel err %.2e, median %.2e, 99.9%% quantile %.2e (n=%d)' % (rel[okm].max(), np.median(rel[okm]), np.quantile(rel[okm], 0.999), okm.sum()))
worst = np.argsort(-np.where(okm, rel, 0))[:5]
for i in worst:
    print('     beta=%.6f beta1=%.4f r=%.3f g=%.5g m=%.9f w=%.6g  beta x=%.8g  rGamma-1=%.8g' % (beta[i], beta1[i], r[i], g[i], mc[i], w[i], lhs[i], rhs[i]))
print('   range of w at crossings: [%.3g, %.3g]; share with g>2mu: %.3f' % (w.min(), w.max(), (g > 2 * (1 + beta1) / (1 - beta1)).mean()))

# ---------- Approach B ----------
def crossing_from_w(w, beta, beta1, r):
    """solve Im(D conj N)=0 (quadratic in m), return list of (m,k)"""
    z = np.exp(1j * w); eb = 1 - beta
    D1 = (z - beta) * (z - 1) * (z - beta1)             # D = (z-m) D1
    N1 = z * (z - beta); N2 = -eb * r * z ** 2 * (z - 1)  # N = (z-m) N1 + N2
    A = (D1 * np.conj(N1)).imag                        # coefficient of |z-m|^2 = 1 - 2 m cos w + m^2
    B = D1 * np.conj(N2)                               # (z-m) B
    c2 = A; c1 = -2 * A * np.cos(w) - B.imag; c0 = A + (z * B).imag
    out = []
    for mm in np.roots([c2, c1, c0]):
        if abs(mm.imag) < 1e-12:
            mm = mm.real
            Dv = (z - beta) * (z - mm) * (z - 1) * (z - beta1)
            Nv = z * ((z - beta) * (z - mm) - eb * r * z * (z - 1))
            kk = -Dv / Nv
            out.append((mm, kk))
    return out

M = 20000; cnt = 0; maxres = 0; maxrel = 0; maxeig = 0; maximk = 0; n_out = 0
for _ in range(M):
    w = rng.uniform(1e-3, np.pi - 1e-3) if rng.random() < 0.5 else 10 ** rng.uniform(-3, 0)
    be = rng.uniform(0.3, 0.9995); b1 = rng.uniform(0, 0.97) if rng.random() < 0.8 else 0.0; rr = rng.uniform(1.05, 6)
    for mm, kk in crossing_from_w(w, be, b1, rr):
        maximk = max(maximk, abs(kk.imag) / max(1e-300, abs(kk)))
        if 0 <= mm < 1 and kk.real > 0:
            gg = kk.real / (1 - b1)
            z = np.exp(1j * w)
            res = abs(np.polyval(quartic_coeffs(be, mm, b1, gg, rr), z))
            ev = eigs(be, mm, b1, gg, rr)
            de = np.abs(ev - z).min()
            x = (1 - mm) / (1 - be)
            rel = abs(be * x - (rr * Gamma(w, gg, b1) - 1)) / max(1e-12, be * x)
            cnt += 1; maxres = max(maxres, res); maxrel = max(maxrel, rel); maxeig = max(maxeig, de)
        else:
            n_out += 1
print('B: crossings found with m in [0,1), k>0:', cnt, ' (other real roots of the quadratic:', n_out, ')')
print('   max |Im k|/|k| = %.2e ; max |quartic(e^{jw})| = %.2e ; max dist to nearest eigenvalue of 4x4 map = %.2e ; max rel err of relation = %.2e' % (maximk, maxres, maxeig, maxrel))
