"""Linearised common-mode (batch-mean logit) loop of DINO, discrete time.
  u' = u - a (u/tau_s - (v - c)/tau_t)       student mean-logit deviation (a = effective learning gain)
  v' = beta v + (1-beta) u'                  EMA teacher
  c' = m c + (1-m) v                          centring EMA (uses the teacher's current batch mean)
Stable iff spectral radius < 1. Prints the critical centring momentum m* (largest stable m) per (tau_t, beta, a)."""
import numpy as np
TAU_S = 0.1
def M(a, tau_t, beta, m):
    A = np.array([[1 - a / TAU_S, a / tau_t, -a / tau_t], [0, beta, 0], [0, 1 - m, m]], float)
    A[1] = [(1 - beta) * A[0, 0], beta + (1 - beta) * A[0, 1], (1 - beta) * A[0, 2]]
    return A
def rho(*args): return np.abs(np.linalg.eigvals(M(*args))).max()
def mstar(a, tau_t, beta):
    ms = 1 - np.logspace(-6, 0, 400)[::-1]   # from 1-1e-6 up to 0
    ms = np.sort(1 - np.logspace(-6, 0, 600))
    ok = [m for m in ms if rho(a, tau_t, beta, m) < 1]
    return max(ok) if ok else None
if __name__ == "__main__":
    print("no centring (m = 1): spectral radius")
    for tau in (0.04, 0.07, 0.1, 0.12):
        print(f"  tau_t={tau}: " + " ".join(f"a={a}: {rho(a, tau, 0.996, 1.0):.5f}" for a in (1e-3, 1e-2)))
    print("\ncritical centring momentum m* (stable iff m < m*); 1-m* shown")
    for beta in (0.0, 0.9, 0.99, 0.996):
        for a in (1e-4, 1e-3, 1e-2):
            print(f"  beta={beta:<6} a={a:<6} " + "  ".join(
                f"tau_t={t}: {('%.2e' % (1 - mstar(a, t, beta))) if mstar(a, t, beta) is not None else 'none'}"
                for t in (0.02, 0.04, 0.07, 0.09)))
