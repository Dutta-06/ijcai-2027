import numpy as np
from margin_theory import rho

def stable(beta, x, r, kappa, b1):
    m = 1 - x * (1 - beta)
    return rho(beta, m, r, kappa, b1) < 1 - 1e-10

def xcrit(beta, r, kappa, b1):
    """largest x at which the loop is unstable (so stable for all x above it), by coarse scan + bisection"""
    eb = 1 - beta; xmax = (1 - 1e-6) / eb
    xs = np.concatenate([np.linspace(0.05, 6.0, 600), np.linspace(6.0, xmax, 200)]) if xmax > 6 else np.linspace(0.05, xmax, 800)
    st = np.array([stable(beta, x, r, kappa, b1) for x in xs])
    if not st[-1]: return np.inf
    if st.all(): return 0.0
    i = np.where(~st)[0].max()          # last unstable grid point
    lo, hi = xs[i], xs[i + 1]
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if stable(beta, mid, r, kappa, b1): hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)

def robust(beta, r, b1, kmax=None):
    """sup over student gains kappa (within the student's own stable range) of the critical x"""
    klim = 2 * (1 + b1) / (1 - b1)
    ks = np.exp(np.linspace(np.log(1e-3), np.log(min(klim * 0.999, kmax or klim)), 240))
    vals = np.array([xcrit(beta, r, k, b1) for k in ks])
    j = int(np.argmax(vals))
    # refine around the maximum
    lo, hi = ks[max(j - 1, 0)], ks[min(j + 1, len(ks) - 1)]
    ks2 = np.linspace(lo, hi, 60); v2 = np.array([xcrit(beta, r, k, b1) for k in ks2]); j2 = int(np.argmax(v2))
    return v2[j2], ks2[j2], ks, vals

if __name__ == "__main__":
    r = 2.5; xs_ = r - 1
    print("tau_t = 0.04 (r = 2.5, x* = 1.5).  X = sup over student gains of the critical x")
    print(f"{'beta':>7} {'1-beta':>7} {'1/beta':>7} | {'b1=0: X/x*':>11} {'at kappa':>9} | {'b1=0.9: X/x*':>12} {'at kappa':>9} | leading order")
    for beta in (0.999, 0.996, 0.99, 0.98, 0.97, 0.96, 0.95, 0.938, 0.92, 0.90, 0.88):
        X0, k0, _, _ = robust(beta, r, 0.0)
        X9, k9, ks, vals = robust(beta, r, 0.9)
        eb = 1 - beta; Q = (1.9 / (4 * 0.1)) ** 2
        lead = 1 / (beta * (1 - r * Q * eb * eb)) if r * Q * eb * eb < 1 else float('inf')
        print(f"{beta:7.3f} {eb:7.3f} {1 / beta:7.3f} | {X0 / xs_:11.3f} {k0:9.2f} | {X9 / xs_:12.3f} {k9:9.2f} | {lead:6.3f}")
    print("\nrange of student gains for which the 16x standard rule (beta=0.938, m=0.9, x/x*=1.073) is unstable, b1=0.9:")
    beta = 0.996 ** 16; x = 0.1 / (1 - beta)
    ks = np.exp(np.linspace(np.log(1e-3), np.log(37.9), 4000)); un = [k for k in ks if not stable(beta, x, r, k, 0.9)]
    print(f"  beta={beta:.4f} x={x:.3f} x/x*={x / xs_:.3f}: unstable for kappa in [{min(un):.3f}, {max(un):.2f}]" if un else "  stable for all kappa")
    un0 = [k for k in np.linspace(0.001, 1.999, 4000) if not stable(beta, x, r, k, 0.0)]
    print(f"  without momentum (b1=0): " + (f"unstable for kappa in [{min(un0):.3f}, {max(un0):.3f}]" if un0 else "stable for all kappa"))
    print("\nother teacher temperatures, b1 = 0.9: X/x* (x*)")
    print("beta    " + "  ".join(f"tau_t={t:<5}" for t in (0.03, 0.04, 0.05, 0.06, 0.07)))
    for beta in (0.97, 0.95, 0.938, 0.88):
        print(f"{beta:<7} " + "  ".join(f"{robust(beta, 0.1 / t, 0.9)[0] / (0.1 / t - 1):5.3f} ({0.1 / t - 1:4.2f})" for t in (0.03, 0.04, 0.05, 0.06, 0.07)))
