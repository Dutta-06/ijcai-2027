"""The momentum margin as a one-dimensional scan (pure Python, no numpy needed by the checker).
Root locus in the student's gain: the characteristic polynomial is D(z) + k N(z), k = kappa (1 - b1),
  D = (z-beta)(z-m)(z-1)(z-b1),   N = z[(z-beta)(z-m) - eb r z (z-1)],   eb = 1 - beta.
A root sits at z = exp(j w) for some gain k > 0 exactly when -D/N is real and positive. "Real" is a quadratic in m:
  A m^2 + B m + C = 0,  A = (1-b1)|z-beta|^2,  B = 2c eb r [(beta+b1) - 2 beta b1 cos w] - 2 A cos w,  C = A - 2c eb r (1 - beta b1),
with c = 1 - cos w.  X(beta, b1, r) is the largest x = (1-m)/eb over w in (0, pi) and both roots with 0 < k < 2(1+b1)
(the range of gains for which the student's own update is stable)."""
import math, cmath

def momentum_bound(beta, r, b1=0.9, n=20000, kmax=None):
    eb = 1 - beta; best = (0.0, None, None); klim = 2 * (1 + b1) if kmax is None else kmax * (1 - b1)
    for i in range(1, n):
        w = math.pi * (i / n) ** 2            # denser at low frequency, where the worst case sits
        cw = math.cos(w); c = 1 - cw; z = cmath.exp(1j * w)
        A = (1 - b1) * (1 - 2 * beta * cw + beta * beta)
        B = 2 * c * eb * r * ((beta + b1) - 2 * beta * b1 * cw) - 2 * A * cw
        C = A - 2 * c * eb * r * (1 - beta * b1)
        disc = B * B - 4 * A * C
        if disc < 0: continue
        for sgn in (1, -1):
            m = (-B + sgn * math.sqrt(disc)) / (2 * A)
            if not (0 <= m < 1): continue
            D = (z - beta) * (z - m) * (z - 1) * (z - b1); N = z * ((z - beta) * (z - m) - eb * r * z * (z - 1))
            k = (-D / N).real
            if 0 < k < klim and (1 - m) / eb > best[0]: best = ((1 - m) / eb, k / (1 - b1), w)
    return best

if __name__ == "__main__":
    import numpy as np
    from fastbound import robust
    from margin_theory import rho
    print("scan vs two-dimensional search (X/x*, worst gain):")
    for b1 in (0.5, 0.8, 0.9, 0.95):
        for beta in (0.996, 0.97, 0.95, 0.9379, 0.88):
            for tt in (0.04, 0.06):
                r = 0.1 / tt; X, k, w = momentum_bound(beta, r, b1); Xr, kr = robust(beta, r, b1)
                print(f"  b1={b1} beta={beta} tau_t={tt}: scan {X / (r - 1):.4f} (kappa {k:.3f}, period {2 * math.pi / w:.0f})   2-D {Xr / (r - 1):.4f} (kappa {kr:.3f})")
    print("stable at the fastest centre (m = 0) for every student gain in the student's own stable range?")
    for b1 in (0.0, 0.5, 0.9, 0.95):
        for beta in (0.996, 0.97, 0.9379, 0.88):
            kl = 2 * (1 + b1) / (1 - b1) if b1 > 0 else 2.0
            ks = np.exp(np.linspace(np.log(1e-3), np.log(kl * 0.999), 400)); rr = [rho(beta, 0.0, 2.5, k, b1) for k in ks]
            bad = ks[np.array(rr) >= 1]
            print(f"  b1={b1} beta={beta}: max rho over gains = {max(rr):.4f}" + (f"   UNSTABLE for kappa in [{bad.min():.3f}, {bad.max():.3f}]" if len(bad) else ""))
