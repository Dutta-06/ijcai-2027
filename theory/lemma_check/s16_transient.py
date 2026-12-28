"""Item 8 side check: transient amplification sup_n ||A^n||_2 of the (stable) LTI map, k=16, beta1=0.9, tau_t=0.04."""
import numpy as np
from common import A_matrix
beta = 0.996 ** 16; r = 2.5; b1 = 0.9; xs = 1.5
for ratio in [1.30, 1.5, 2.15, 8.74]:
    m = 1 - ratio * xs * (1 - beta)
    out = []
    for g in [0.05, 0.2, 0.34, 1.0, 5.0, 20.0, 37.0]:
        A = A_matrix(beta, m, b1, g, r); P = np.eye(4); best = 1.0
        for n in range(4000):
            P = P @ A; best = max(best, np.linalg.norm(P, 2))
        out.append('g=%g: %.1f' % (g, best))
    print('x/x*=%.2f (m=%.4f): sup_n ||A^n||_2 : %s' % (ratio, m, ' | '.join(out)))
