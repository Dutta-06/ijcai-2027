"""Aside (outside the file under review): the supplement quotes X/x* = 1.08, 1.18, 1.26, 2.00 at beta = 0.97, 0.95, 0.938, 0.88
and crossings 1.08, 1.18, 1.25, 1.5 for a single gain between 0.25 and 0.29 (beta1=0.9, tau_t=0.04)."""
import numpy as np
from xcalc import X_A, first_unstable_x
r = 2.5; xs = 1.5; b1 = 0.9
for beta in [0.97, 0.95, 0.938, 0.88, 0.996 ** 16, 0.996 ** 32]:
    a = X_A(beta, b1, r)
    xc = [first_unstable_x(beta, b1, r, [g], nscan=400)[0][0] / xs for g in (0.25, 0.27, 0.29)]
    print('beta=%.6f: X/x*=%.4f ; crossing x/x* at g=0.25,0.27,0.29: %.3f %.3f %.3f ; discrete correction 1/beta=%.3f' % (beta, a['X'] / xs, xc[0], xc[1], xc[2], 1 / beta))
