"""Nonlinear toy: N unit-norm patch features in R^dim. A degradation force pulls every feature toward the common mean
direction (patch features becoming alike, as reported for long DINOv3 training). The Gram loss pulls the student
Gram matrix P P^T toward a frozen reference G = P_T P_T^T, where P_T is an EMA teacher (rate kap) snapshotted every T
steps. Measures s = mean off-diagonal cosine over time.
Prediction (linear sampled-data theory, lam >> drift): with refresh, s rises at rate ~ (d/lam) * (1 - exp(-kap T)) / T,
where d is the unanchored drift of s and lam the anchoring gain (calibrated once from the frozen-reference offset)."""
import numpy as np
def run(steps, a, w, kap, T, refresh=True, N=64, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((N, dim)); P /= np.linalg.norm(P, axis=1, keepdims=True)
    PT = P.copy(); G = PT @ PT.T
    off = ~np.eye(N, dtype=bool); s = []
    for t in range(steps):
        m = P.mean(0); m /= np.linalg.norm(m)
        grad_deg = a * (m[None, :] - P)                         # degradation: pull toward common direction
        grad_gram = -w * (4.0 / N) * ((P @ P.T - G) @ P) if w > 0 else 0.0
        P = P + grad_deg + grad_gram; P /= np.linalg.norm(P, axis=1, keepdims=True)
        PT = (1 - kap) * PT + kap * P; PTn = PT / np.linalg.norm(PT, axis=1, keepdims=True)
        if refresh and T and (t + 1) % T == 0: G = PTn @ PTn.T
        s.append((P @ P.T)[off].mean())
    return np.array(s)
a, kap, steps = 2e-4, 1e-3, 60000
s0 = run(steps, a, 0.0, kap, 0)                       # no anchoring
d = (s0[5000] - s0[1000]) / 4000                      # unanchored drift of s (early, ~linear regime)
print(f"unanchored: s(0)={s0[0]:.3f} s(5k)={s0[5000]:.3f} s(60k)={s0[-1]:.3f}  drift d={d:.2e}/step")
for w in (0.002, 0.02):
    sf = run(steps, a, w, kap, 0, refresh=False)       # frozen reference: offset = d/lam
    lam = d / (sf[20000:].mean() - s0[0] + 1e-12)
    print(f"\nw={w}: frozen reference -> s settles at {sf[20000:].mean():.4f} (offset {sf[20000:].mean()-s0[0]:.4f}), lam_eff = {lam:.2e}/step  (lam/d-ratio check)")
    print(f"  {'T':>7} {'measured rate':>14} {'predicted':>11} {'ratio':>7}")
    for T in (100, 1000, 5000, 20000):
        sr = run(steps, a, w, kap, T)
        rate = (sr[-1] - sr[steps // 3]) / (steps - steps // 3)
        pred = (d / lam) * (1 - np.exp(-kap * T)) / T
        print(f"  {T:>7} {rate:>14.2e} {pred:>11.2e} {rate / pred if pred else float('nan'):>7.2f}")
print(f"\nweak anchoring below the drift (w=0.0002):")
sw = run(steps, a, 0.0002, kap, 0, refresh=False); print(f"  frozen ref: s(60k)={sw[-1]:.3f} vs unanchored {s0[-1]:.3f}")
