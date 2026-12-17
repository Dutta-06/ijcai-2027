"""Does a common quadratic Lyapunov function exist for the reduced common loop
   J(d) = [[k(d-1), -k d], [e, -e]]  for all d in [0, g]  whenever  e > k (g - 1)?
For 2x2 Hurwitz A, B: CQLF exists iff A B and A B^{-1} have no negative real eigenvalues (Shorten & Narendra 1998).
Since the LMI in P is affine in d, a CQLF for the endpoints d = 0 and d = g covers the whole interval."""
import numpy as np
rng = np.random.default_rng(1)
J = lambda k, e, d: np.array([[k * (d - 1), -k * d], [e, -e]])
def cqlf(A, B):
    for M in (A @ B, A @ np.linalg.inv(B)):
        ev = np.linalg.eigvals(M)
        if np.any((np.abs(ev.imag) < 1e-12) & (ev.real < 0)): return False
    return True
fail = 0; N = 100000; worst = None
for _ in range(N):
    k = 10 ** rng.uniform(-5, 0); g = 1 + 10 ** rng.uniform(-3, 1.5); e = k * (g - 1) * (1 + 10 ** rng.uniform(-3, 2))
    if not cqlf(J(k, e, 0.0), J(k, e, g)):
        fail += 1; worst = (k, g, e)
print(f"CQLF fails in {fail}/{N} cases with e > k(g-1)", worst)
# where exactly does it fail? scan margin
for g in (1.5, 2.5, 5, 20):
    k = 1e-3
    ok = [mult for mult in np.logspace(-3, 2, 400) if cqlf(J(k, k * (g - 1) * (1 + mult), 0), J(k, k * (g - 1) * (1 + mult), g))]
    print(f" g={g}: CQLF exists for all margins tested? {len(ok)==400}; smallest working margin {min(ok) if ok else None}")
