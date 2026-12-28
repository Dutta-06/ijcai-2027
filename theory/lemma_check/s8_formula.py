"""Item 5d/5e: leading-order formula vs exact X (beta1=0.9, tau_t=0.04), omega^2 ~ eb^2 x, worst gain; role of the k upper limit."""
import numpy as np
from xcalc import X_A, X_B
r = 2.5; xs = r - 1; b1 = 0.9
print(' 1-beta | exact X/x* | formula | formula/exact-1 | w^2/(eb^2 X) | worst g | period | (iii)+(iv) bound at that w')
def Vmax(w, b1):
    mu = (1 + b1) / (1 - b1); chi = 1 - np.cos(w); sig = np.sqrt(2 / (2 + (mu ** 2 - 1) * chi))
    return (mu - 1) * (1 + sig) / (2 * (mu * sig - 1))
ebs = [1e-4, 3e-4, 1e-3, 0.002, 0.004, 0.008, 0.012, 0.016, 0.02, 0.025, 0.028, 0.029, 0.03, 0.031, 0.032, 0.035, 0.04, 0.05, 0.06, 0.08, 0.10, 0.11, 0.115, 0.118, 0.1187, 0.12, 0.12037]
rows = []
for eb in ebs:
    beta = 1 - eb
    a = X_A(beta, b1, r)
    den = beta - r * (eb / (2 * (1 - b1))) ** 2
    f = 1 / den
    ex = a['X'] / xs
    rows.append((eb, ex, f))
    print(' %.5f | %.6f | %9.5f | %+9.4f%% | %.4f | %.4f | %7.1f | %.5f' % (eb, ex, f, 100 * (f / ex - 1), a['w'] ** 2 / (eb ** 2 * a['X']), a['g'], 2 * np.pi / a['w'], (r * Vmax(a['w'], b1) - 1) / beta / xs))
# where does the error cross 2% ?
lo, hi = 0.02, 0.05
for _ in range(30):
    mid = 0.5 * (lo + hi); beta = 1 - mid
    e = (1 / (beta - r * (mid / (2 * (1 - b1))) ** 2)) / (X_A(beta, b1, r, n=100001)['X'] / xs) - 1
    if e < 0.02: lo = mid
    else: hi = mid
print('formula error reaches +2%% at 1-beta = %.5f ; the formula has a pole at 1-beta = %.5f and is negative beyond' % (lo, (-1 + np.sqrt(1 + 4 * r / (4 * (1 - b1) ** 2))) / (2 * r / (4 * (1 - b1) ** 2))))
# sign of the error for small eb : is the formula always above the exact value?
print('sign of (formula - exact) over 1-beta in [1e-4, 0.118]: min rel diff = %+.3e' % min(f / ex - 1 for eb, ex, f in rows if eb < 0.1187))

print('\nworst gain for slow teachers (k=1.. beta=0.996^k and smaller rates) vs 2(1-beta1):')
for b1_ in [0.0, 0.5, 0.8, 0.9, 0.95]:
    out = []
    for eb in [1e-4, 1e-3, 0.004, 0.0316, 0.0621, 0.1204]:
        a = X_A(1 - eb, b1_, r)
        out.append('%.4f' % a['g'])
    print('  beta1=%.2f: 2(1-beta1)=%.2f, 2mu=%.1f ; worst g at 1-beta=1e-4,1e-3,.004,.0316,.0621,.1204: %s' % (b1_, 2 * (1 - b1_), 2 * (1 + b1_) / (1 - b1_), ' '.join(out)))

print('\nrole of the upper limit g<2mu (the text says only "real and positive"): X/x* with k unrestricted above vs restricted, tau_t=0.04')
for b1_ in [0.0, 0.5, 0.8, 0.9, 0.95]:
    out = []
    for kk in [1, 4, 8, 16, 24, 32]:
        beta = 0.996 ** kk
        a = X_A(beta, b1_, r); u = X_A(beta, b1_, r, kmax=np.inf)
        out.append('%.4f/%.4f(g=%.2f)' % (a['X'] / xs, u['X'] / xs, u['g']))
    print('  beta1=%.2f: restricted/unrestricted: %s' % (b1_, '  '.join(out)))
