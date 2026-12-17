"""Is the anchoring gain state-dependent? Freeze the reference at different degradation levels s_ref, measure the
offset at equilibrium and lam(s_ref) = f(s*) / (s* - s_ref); then rerun the trajectory test with lam(s)."""
import numpy as np
def make(N=64, dim=32, seed=0):
    rng = np.random.default_rng(seed); P = rng.standard_normal((N, dim)); return P / np.linalg.norm(P, axis=1, keepdims=True)
def step(P, a, w, G, N=64):
    m = P.mean(0); m /= np.linalg.norm(m)
    P = P + a * (m[None, :] - P) - (w * (4.0 / N) * ((P @ P.T - G) @ P) if w else 0.0)
    return P / np.linalg.norm(P, axis=1, keepdims=True)
off = ~np.eye(64, dtype=bool); S = lambda P: (P @ P.T)[off].mean()
a, kap = 2e-4, 1e-3
# unanchored trajectory and drift law
P = make(); traj = []; snaps = {}
for t in range(40000):
    traj.append(S(P)); P = step(P, a, 0, None)
    for lvl in (0.0, 0.2, 0.4, 0.6, 0.8):
        if lvl not in snaps and traj[-1] >= lvl: snaps[lvl] = P.copy()
traj = np.array(traj); ds = np.gradient(traj); o = np.argsort(traj); f_of = lambda s: np.interp(s, traj[o], ds[o])
for w in (0.002, 0.02):
    lam_pts = []
    for lvl, P0 in sorted(snaps.items()):
        G = P0 @ P0.T; sref = S(P0); P = P0.copy()
        for t in range(15000): P = step(P, a, w, G)
        sstar = S(P); lam_pts.append((sref, f_of(sstar) / max(sstar - sref, 1e-9), sstar))
    print(f"w={w}: (s_ref, lam, s*) =", [(round(x, 3), f"{l:.2e}", round(y, 3)) for x, l, y in lam_pts])

# trajectory test with state-dependent gain lam(r)
def toy_traj(w, T, steps=40000):
    P = make(); PT = P.copy(); G = P @ P.T; out = []
    for t in range(steps):
        P = step(P, a, w, G); PT = (1 - kap) * PT + kap * P
        if T and (t + 1) % T == 0:
            PTn = PT / np.linalg.norm(PT, axis=1, keepdims=True); G = PTn @ PTn.T
        out.append(S(P))
    return np.array(out)
def reduced(lam_fn, T, steps=40000):
    s = v = r = traj[0]; out = []
    for t in range(steps):
        s = s + f_of(s) - lam_fn(r) * (s - r); v = (1 - kap) * v + kap * s
        if T and (t + 1) % T == 0: r = v
        out.append(s)
    return np.array(out)
checks = (5000, 10000, 20000, 39999)
for w, pts in ((0.002, None), (0.02, None)):
    lp = []
    for lvl, P0 in sorted(snaps.items()):
        G = P0 @ P0.T; sref = S(P0); P = P0.copy()
        for t in range(15000): P = step(P, a, w, G)
        lp.append((sref, f_of(S(P)) / max(S(P) - sref, 1e-9)))
    xs, ls = zip(*lp); lam_fn = lambda r, xs=xs, ls=ls: np.interp(r, xs, ls)
    lam0 = ls[0]
    print(f"\nw={w}:  toy / reduced(lam(r)) / reduced(const lam)")
    for T in (100, 1000, 5000):
        st, sr, sc = toy_traj(w, T), reduced(lam_fn, T), reduced(lambda r: lam0, T)
        print(f"  T={T:>5} " + "  ".join(f"t={c}: {st[c]:.3f}/{sr[c]:.3f}/{sc[c]:.3f}" for c in checks))
