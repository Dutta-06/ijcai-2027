"""Trajectory test: reduced 3-state model (s, v, r) with the toy's measured drift law f(s), vs the full nonlinear toy.
lam calibrated ONCE per weight from the frozen-reference run; then s(t) is predicted for every refresh period T."""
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
a, kap, steps = 2e-4, 1e-3, 40000
s0 = run(steps, a, 0.0, kap, 0)
# drift law f(s) from the unanchored trajectory
ds = np.gradient(s0); grid = np.linspace(0, 1, 201)
order = np.argsort(s0); f_of = lambda s: np.interp(s, s0[order], ds[order])
def reduced(lam, T, steps, s_init):
    s = v = r = s_init; out = []
    for t in range(steps):
        s = s + f_of(s) - lam * (s - r); v = (1 - kap) * v + kap * s
        if T and (t + 1) % T == 0: r = v
        out.append(s)
    return np.array(out)
checks = (2000, 5000, 10000, 20000, 39999)
for w in (0.002, 0.02):
    sf = run(steps, a, w, kap, 0, refresh=False); s_star = sf[15000:].mean()
    lam = f_of(s_star) / (s_star - s0[0])
    print(f"\nw={w}: frozen s*={s_star:.4f}, local drift f(s*)={f_of(s_star):.2e}, lam={lam:.2e}")
    print(f"  {'T':>6} " + " ".join(f"{'t=' + str(c):>16}" for c in checks) + "   (toy / reduced)")
    for T in (100, 1000, 5000, 20000, None):
        st = run(steps, a, w, kap, T or 0, refresh=bool(T)); sr = reduced(lam, T, steps, s0[0])
        print(f"  {str(T):>6} " + " ".join(f"{st[c]:>7.3f}/{sr[c]:<7.3f}" for c in checks))
