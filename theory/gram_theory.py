"""Gram anchoring as sampled-data feedback (linear common-mode model).
s: dense-degradation coordinate of the student (e.g. mean off-diagonal patch cosine, measured from the reference level)
v: same coordinate for the EMA teacher; r: the frozen Gram-teacher reference (snapshot of v at each refresh).
Between refreshes:  s' = a s - lam (s - r),  v' = kap (s - v),  r' = 0.   Every T: r <- v.
a > 0: growth rate of the degradation mode under the main SSL loss; lam: anchoring gain (w_Gram x curvature x lr);
kap = 1 - beta (teacher EMA rate). Stability of the loop = spectral radius of the period map < 1."""
import numpy as np
from scipy.linalg import expm
def period_map(a, lam, kap, T):
    A = np.array([[a - lam, 0.0, lam], [kap, -kap, 0.0], [0.0, 0.0, 0.0]])
    R = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 1.0, 0]])     # r <- v at refresh
    return R @ expm(A * T)
def rho(a, lam, kap, T): return max(abs(np.linalg.eigvals(period_map(a, lam, kap, T))))
def ratchet_pred(a, lam, kap, T):   # fast-anchor closed form (lam >> a, lam T >> 1)
    g = lam / (lam - a); return 1 + (g - 1) * (1 - np.exp(-kap * T))
a, kap = 1e-4, 1e-4          # per-iteration rates (illustrative: slow degradation, beta = .9999)
print("== spectral radius of the period map (per refresh) and growth rate per iteration; a=1e-4, kappa=1e-4")
print(f"{'lam':>8} {'T':>8} {'rho':>10} {'pred(fast)':>11} {'rate/iter':>11} {'vs a':>8}")
for lam in (5e-5, 2e-4, 1e-3, 1e-2):
    for T in (10, 1000, 10000, 100000):
        r = rho(a, lam, kap, T); rate = np.log(r) / T
        pr = ratchet_pred(a, lam, kap, T) if lam > a else float("nan")
        print(f"{lam:>8.0e} {T:>8d} {r:>10.5f} {pr:>11.5f} {rate:>11.2e} {rate / a:>8.3f}")
print("\n== no refresh (r fixed): stable iff lam > a")
for lam in (5e-5, 1e-4, 2e-4):
    A = np.array([[a - lam, lam], [0.0, 0.0]]); print(f"  lam={lam:.0e}: eig(s-block) = {a - lam:+.1e} -> {'stable' if a - lam < 0 else 'unstable'}")
print("\n== continuous refresh limit (T -> 0, r = v): Jacobian [[a-lam, lam],[kap, -kap]], det = -kap*a < 0 -> unstable for any lam")
for lam in (1e-3, 1e-2):
    J = np.array([[a - lam, lam], [kap, -kap]]); print(f"  lam={lam:.0e}: eigs {np.round(np.linalg.eigvals(J), 7)}")
