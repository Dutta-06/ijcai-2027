"""Numerical checks of THEORY_v0.
[A] Sample-mode block (continuous time, rows): w' = -al (w A - wb B), wb' = ka (w - wb), A = S/tau_s, B = C/tau_t.
    Claim: Hurwitz iff A - B > 0 (i.e. tau_t > rho_max tau_s), for every al, ka > 0.  Also discrete time, small eta.
[B] Common mode: claim 1-m > (1-beta)(r-1) is SUFFICIENT for Routh-Hurwitz, for every g_s > 0; and
    discrete-time 3x3 map stable under the same condition when steps are small."""
import numpy as np
rng = np.random.default_rng(0)
viol = 0; n = 0
for trial in range(3000):
    p = rng.integers(2, 7)
    G = rng.normal(size=(p, p)); S = G @ G.T + 0.1 * np.eye(p)
    U, _ = np.linalg.qr(rng.normal(size=(p, p))); R = (U * rng.uniform(0.01, 1.0, p)) @ U.T   # 0 < R <= I
    w_, V_ = np.linalg.eigh(S); Sh = (V_ * np.sqrt(w_)) @ V_.T; C = Sh @ R @ Sh            # cross-view cov
    L = np.linalg.inv(np.linalg.cholesky(S)); rho = np.linalg.eigvalsh(L @ C @ L.T).max()
    tau_s = 0.1; tau_t = tau_s * rho * rng.uniform(0.7, 1.3)
    al, ka = 10 ** rng.uniform(-3, 1), 10 ** rng.uniform(-4, 1)
    A, B = S / tau_s, C / tau_t
    M = np.block([[-al * A, ka * np.eye(p)], [al * B, -ka * np.eye(p)]])   # row-vector convention [w wb] M
    stable = np.linalg.eigvals(M).real.max() < 0
    claim = np.linalg.eigvalsh(A - B).min() > 0
    n += 1; viol += stable != claim
print(f"[A] continuous time: {viol} disagreements out of {n} random (S, C, tau_t, alpha, kappa)")
viol = n = 0
for trial in range(3000):
    p = rng.integers(2, 6)
    G = rng.normal(size=(p, p)); S = G @ G.T + 0.1 * np.eye(p)
    C = S * rng.uniform(0.2, 0.95) ; tau_s = 0.1
    L = np.linalg.inv(np.linalg.cholesky(S)); rho = np.linalg.eigvalsh(L @ C @ L.T).max()
    tau_t = tau_s * rho * rng.uniform(0.8, 1.2)
    lam = np.linalg.eigvalsh(S).max()
    eta = 10 ** rng.uniform(-4, -2) * tau_s ** 2 / lam; beta = 1 - 10 ** rng.uniform(-4, -0.5)
    A, B = S / tau_s, C / tau_t; I = np.eye(p)
    # rows: w+ = w (I - eta A) + wb eta B ; wb+ = beta wb + (1-beta) w+
    T = np.block([[I - eta * A, (1 - beta) * (I - eta * A)], [eta * B, beta * I + (1 - beta) * eta * B]])
    stable = np.abs(np.linalg.eigvals(T)).max() < 1
    claim = np.linalg.eigvalsh(A - B).min() > 0
    n += 1; viol += stable != claim
print(f"[A] discrete time, small eta, any beta: {viol} disagreements out of {n}")
bad = 0; n = 0; tight = []
for trial in range(200000):
    gs = 10 ** rng.uniform(-5, 1); r = rng.uniform(1.0, 10); eb = 10 ** rng.uniform(-5, 0)
    em = eb * (r - 1) * (1 + 10 ** rng.uniform(-4, 1))
    gt = r * gs
    a2 = gs + eb + em; a1 = eb * (gs - gt) + gs * em + eb * em; a0 = gs * eb * em
    ok = a2 > 0 and a1 > 0 and a2 * a1 > a0
    n += 1; bad += not ok
print(f"[B] sufficiency of 1-m > (1-beta)(r-1): {bad} RH failures out of {n}")
# necessity in the slow-teacher limit: just below the bound must be unstable when g_s >> eps_beta
bad = 0
for trial in range(20000):
    eb = 10 ** rng.uniform(-5, -2); gs = eb * 10 ** rng.uniform(3, 5); r = rng.uniform(1.05, 10)
    em = eb * (r - 1) * 0.98; gt = r * gs
    a2 = gs + eb + em; a1 = eb * (gs - gt) + gs * em + eb * em; a0 = gs * eb * em
    bad += (a2 > 0 and a1 > 0 and a2 * a1 > a0)
print(f"[B] slow-teacher necessity (2% below bound, g_s >= 1e3 eps_beta): {bad} cases wrongly stable out of 20000")
