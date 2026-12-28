"""Item 5b and item 6 (table): X/x* by the two routes."""
import numpy as np, time
from xcalc import X_A, X_B
t0 = time.time()
table = {  # printed values
 (0.04, 0.0): ['1.00', '1.02', '1.03', '1.07', '1.11', '1.15'],
 (0.04, 0.5): ['1.00', '1.02', '1.04', '1.08', '1.13', '1.19'],
 (0.04, 0.8): ['1.00', '1.02', '1.05', '1.13', '1.24', '1.39'],
 (0.04, 0.9): ['1.01', '1.03', '1.09', '1.26', '1.55', '2.00'],
 (0.04, 0.95): ['1.01', '1.07', '1.21', '1.71', '2.62', 'none'],
 (0.07, 0.9): ['1.01', '1.03', '1.07', '1.20', '1.40', '1.72'],
}
ks = [1, 4, 8, 16, 24, 32]
print('columns: k | beta | printed | A: X/x* (w, g, period) | B: X/x* (g, period) | A-B rel diff | flags')
for (tau, b1), printed in table.items():
    r = 0.1 / tau; xs = r - 1
    print('--- tau_t=%.2f  r=%.6f  x*=%.6f  beta1=%.2f  (2mu=%.1f)' % (tau, r, xs, b1, 2 * (1 + b1) / (1 - b1)))
    for kk, pr in zip(ks, printed):
        beta = 0.996 ** kk
        a = X_A(beta, b1, r)
        b = X_B(beta, b1, r)
        xa = a['X'] / xs; xb = b['X'] / xs if np.isfinite(b.get('X', np.nan)) else np.nan
        rnd = '%.2f' % xa if np.isfinite(xa) else 'nan'
        match = 'OK ' if rnd == pr else 'DIFF'
        print(' k=%2d beta=%.6f printed %5s | A %.5f (w=%.5f g=%.4f T=%.1f m=%.4f) | B %.5f (g=%.4f T=%.1f) | %.1e | %s m0unst=%s bands=%d everyMunst=%s x_max=1/eb=%.3f [%.3f x*]' % (
            kk, beta, pr, xa, a['w'], a['g'], 2 * np.pi / a['w'] if np.isfinite(a['w']) else np.nan, a['m'],
            xb, b.get('g', np.nan), 2 * np.pi / b['w'] if 'w' in b else np.nan,
            abs(xa - xb) / xb if np.isfinite(xb) else np.nan, match, b['unstable_at_m0'], b['max_bands'], b['every_m_has_unstable_gain'], 1 / (1 - beta), 1 / (1 - beta) / xs))
print('time %.1fs' % (time.time() - t0))
