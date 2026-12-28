"""Item (ii): F>0 <=> stable (beta1=0, 0<g<=1), against brute-force eigenvalues of the 4x4 map."""
import numpy as np, mpmath as mp
from common import specrad
rng = np.random.default_rng(12345)

def F_of(beta, m, g, r):
    a = 1 - g; eb = 1 - beta
    return (1 - beta * m) * (1 - beta * a) * (1 - m * a) - eb * g * r * (1 - beta * m * a)

def edge(n, kind):
    """samples in [0,1) (kind 'unit') or (0,1] (kind 'gain') with mass near both ends"""
    u = rng.random(n); sel = rng.integers(0, 5, n)
    lo = 10.0 ** rng.uniform(-8, -1, n)
    out = np.where(sel == 0, lo, np.where(sel == 1, 1 - lo, u))
    if kind == 'unit':
        out = np.where(sel == 2, 0.0, out)          # exactly zero sometimes
    else:
        out = np.where(sel == 2, 1.0, out)          # exactly one sometimes
    return out

def exact_stable(beta, m, g, r, dps=60):
    mp.mp.dps = dps
    beta, m, g, r = [mp.mpf(float(v)) for v in (beta, m, g, r)]
    a = 1 - g; eb = 1 - beta
    # cubic from the map with beta1=0 : (z-beta)(z-m)(z-a) - eb g r z (z-1)
    c = [1, -(beta + m + a) - eb * g * r, beta * m + beta * a + m * a + eb * g * r, -beta * m * a]
    rts = mp.polyroots(c, maxsteps=500, extraprec=200)
    return max(abs(x) for x in rts)

N = 600000
beta = edge(N, 'unit'); m = edge(N, 'unit'); g = edge(N, 'gain')
r = rng.uniform(1.05, 6, N)
r[: N // 6] = 1.05; r[N // 6: N // 3] = 6.0
# a targeted set near the claimed boundary x = x*/beta (m near m*), where F changes sign for g near 1
idx = np.arange(N) % 4 == 0
mstar = 1 - (1 - beta) * (r - 1) / np.where(beta > 0, beta, 1)
mm = mstar + rng.normal(0, 1, N) * 10.0 ** rng.uniform(-6, -1, N)
ok = idx & (beta > 0) & (mm >= 0) & (mm < 1)
m = np.where(ok, mm, m)
F = F_of(beta, m, g, r)
rho = specrad(beta, m, 0.0, g, r)
stable = rho < 1
agree = (F > 0) == stable
print('draws', N, ' F>0:', (F > 0).sum(), ' stable:', stable.sum(), ' disagreements:', (~agree).sum())
bad = np.where(~agree)[0]
print('  max |rho-1| among disagreements:', np.abs(rho[bad] - 1).max() if len(bad) else None)
# resolve disagreements in high precision
unres = 0
for i in bad[:400]:
    rr = exact_stable(beta[i], m[i], g[i], r[i])
    mp.mp.dps = 60
    b_, m_, g_, r_ = [mp.mpf(float(v)) for v in (beta[i], m[i], g[i], r[i])]
    a_ = 1 - g_
    Fx = (1 - b_ * m_) * (1 - b_ * a_) * (1 - m_ * a_) - (1 - b_) * g_ * r_ * (1 - b_ * m_ * a_)
    if (Fx > 0) != (rr < 1):
        unres += 1
        print('   REAL MISMATCH', beta[i], m[i], g[i], r[i], 'F=', mp.nstr(Fx, 8), 'rho-1=', mp.nstr(rr - 1, 8))
print('  disagreements re-tested at 60 digits:', min(len(bad), 400), ' genuine mismatches:', unres)

# Second claim: x > x*/beta  => F>0 for all g in (0,1]; and at g=1: F>0 <=> x > x*/beta
x = (1 - m) / np.where(beta < 1, 1 - beta, 1)
cond = beta * x > (r - 1)
viol = cond & ~(F > 0)
print('x>x*/beta but F<=0:', viol.sum(), ' ; of those with F< -1e-13:', (viol & (F < -1e-13)).sum())
viol2 = cond & ~stable & (rho > 1 + 1e-9)
print('x>x*/beta but brute-force unstable (rho>1+1e-9):', viol2.sum())
g1 = np.ones(N)
F1 = F_of(beta, m, g1, r); rho1 = specrad(beta, m, 0.0, g1, r)
mis = ((rho1 < 1) != cond) & (np.abs(rho1 - 1) > 1e-9) & (np.abs(beta * x - (r - 1)) > 1e-9)
print('g=1: stable <=> x>x*/beta mismatches:', mis.sum())
# is the condition x > x*/beta also necessary for g<1 ?  (lemma does not claim it)  quantify
gg = rng.uniform(0.01, 1, N)
st = specrad(beta, m, 0.0, gg, r) < 1
print('fraction of draws with x<x*/beta yet stable at some g<1 (expected >0):', (st & ~cond).mean())
