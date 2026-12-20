"""Fast stability boundary of the discrete-time common-part loop with a momentum student, in the frequency domain.
On the unit circle z = exp(j w) the characteristic equation (z-beta)(z-m) = (1-beta) r z (z-1) H(z) is solved for m:
  m(w) = z - (1-beta) r z (z-1) H(z) / (z-beta),   H(z) = k z / ((z-1)(z-b1) + k z),  k = kappa (1-b1).
A root sits on the unit circle exactly where m(w) is real; x = (1 - m)/(1-beta) there. The critical x is the largest such x
(checked against the root-based computation in margin_theory.py)."""
import numpy as np
W = np.concatenate([np.linspace(1e-5, 0.02, 4000), np.linspace(0.02, np.pi, 40000)[1:]])
Z = np.exp(1j * W)

def crossings(beta, r, kappa, b1):
    k = kappa * (1 - b1); eb = 1 - beta
    H = k * Z / ((Z - 1) * (Z - b1) + k * Z)
    M = Z - eb * r * Z * (Z - 1) * H / (Z - beta)
    im = M.imag; s = np.where(np.sign(im[:-1]) * np.sign(im[1:]) < 0)[0]
    out = []
    for i in s:
        t = im[i] / (im[i] - im[i + 1]); mre = M.real[i] + t * (M.real[i + 1] - M.real[i]); w = W[i] + t * (W[i + 1] - W[i])
        out.append(((1 - mre) / eb, w))
    return out

def xcrit(beta, r, kappa, b1):
    c = [x for x, w in crossings(beta, r, kappa, b1) if 0 < x <= 1 / (1 - beta)]
    return max(c) if c else 0.0

KS9 = np.exp(np.linspace(np.log(2e-3), np.log(37.9), 500))
def robust(beta, r, b1=0.9, kmax=None):
    if b1 == 0.0: ks = np.linspace(0.01, 1.0 if kmax is None else kmax, 200)     # no momentum: gains up to one full step
    else: ks = KS9 if kmax is None else KS9[KS9 <= kmax]
    v = np.array([xcrit(beta, r, k, b1) for k in ks]); j = int(np.argmax(v))
    return v[j], ks[j]

if __name__ == "__main__":
    from margin_theory import rho
    r = 2.5
    print("cross-check against polynomial roots (rho just above / below the boundary):")
    for beta, kappa, b1 in [(0.938, 0.3, 0.9), (0.88, 0.76, 0.9), (0.95, 0.3, 0.9), (0.938, 1.0, 0.0), (0.996, 0.2, 0.9), (0.88, 3.0, 0.9)]:
        xc = xcrit(beta, r, kappa, b1)
        ra = rho(beta, 1 - (xc * 1.01) * (1 - beta), r, kappa, b1); rb = rho(beta, 1 - (xc * 0.99) * (1 - beta), r, kappa, b1)
        print(f"  beta={beta} kappa={kappa} b1={b1}: x_crit/x*={xc / 1.5:.4f}  rho(1.01 x_crit)={ra:.5f}  rho(0.99 x_crit)={rb:.5f}")
    print("\nX/x* = worst case over student gains (tau_t = 0.04):")
    print(f"{'beta':>7} {'1/beta':>7} {'no momentum':>12} {'b1=0.9':>8} {'kappa*':>7} {'w* (rad/step)':>14} {'period':>7}")
    for beta in (0.996, 0.99, 0.98, 0.97, 0.96, 0.95, 0.938, 0.92, 0.90, 0.88):
        X0, _ = robust(beta, r, 0.0); X9, k9 = robust(beta, r, 0.9)
        w = max(crossings(beta, r, k9, 0.9))[1]
        print(f"{beta:7.3f} {1 / beta:7.3f} {X0 / 1.5:12.3f} {X9 / 1.5:8.3f} {k9:7.2f} {w:14.3f} {2 * np.pi / w:7.0f}")
    print("\nother teacher temperatures (b1 = 0.9): X/x*")
    ts = (0.03, 0.04, 0.05, 0.06, 0.07)
    print("beta    " + "  ".join(f"tau_t={t}" for t in ts))
    for beta in (0.97, 0.95, 0.938, 0.88):
        print(f"{beta:<7} " + "  ".join(f"{robust(beta, 0.1 / t)[0] / (0.1 / t - 1):10.3f}" for t in ts))
    print("\nother optimiser momenta (tau_t = 0.04): X/x*")
    print("beta    " + "  ".join(f"b1={b}" for b in (0.0, 0.5, 0.8, 0.9, 0.95)))
    for beta in (0.97, 0.95, 0.938, 0.88):
        print(f"{beta:<7} " + "  ".join(f"{robust(beta, r, b)[0] / 1.5:6.3f}" for b in (0.0, 0.5, 0.8, 0.9, 0.95)))
