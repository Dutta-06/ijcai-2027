"""Leading-order formula error at 1-beta = 0.03 (and 0.01) for other beta1 and tau_t; beta1=0 row closed form."""
import numpy as np
from xcalc import X_A
print('relative error of X ~ x*/(beta - r (eb/(2(1-b1)))^2) in percent')
for tau in [0.03, 0.04, 0.07]:
    r = 0.1 / tau; xs = r - 1
    for b1 in [0.0, 0.5, 0.8, 0.9, 0.95]:
        out = []
        for eb in [0.01, 0.02, 0.03]:
            beta = 1 - eb
            ex = X_A(beta, b1, r)['X'] / xs
            f = 1 / (beta - r * (eb / (2 * (1 - b1))) ** 2)
            out.append('%+.2f%%' % (100 * (f / ex - 1)))
        print('  tau_t=%.2f beta1=%.2f: at 1-beta=0.01,0.02,0.03: %s' % (tau, b1, ' '.join(out)))
# beta1 = 0 row: sup at g->2 (a=-1): F=(1-beta m)(1+beta)(1+m)-2 eb r (1+beta m)=0
print('beta1=0 row from F=0 at a=-1 (g_s->2), compared with 1/beta:')
for k in [1, 4, 8, 16, 24, 32]:
    beta = 0.996 ** k; eb = 1 - beta; r = 2.5
    # (1-beta m)(1+beta)(1+m) - 2 eb r (1+beta m) = 0 -> quadratic in m
    c2 = -beta * (1 + beta); c1 = (1 + beta) * (1 - beta) - 2 * eb * r * beta; c0 = (1 + beta) - 2 * eb * r
    ms = np.roots([c2, c1, c0]); m = ms[(ms > 0) & (ms < 1)][0]
    print('   k=%2d: X/x* = %.5f  (1/beta = %.5f)' % (k, (1 - m) / eb / 1.5, 1 / beta))
