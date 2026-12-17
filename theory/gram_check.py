"""(1) Simulate the reduced linear model in discrete time with the toy's calibrated numbers, to check the closed form.
(2) In the toy, track the TEACHER's s and the reference's s, to see what the reduced model misses."""
import numpy as np
def linear(d, lam, kap, T, steps=60000):
    s = v = r = 0.0; out = []
    for t in range(steps):
        s = s + d - lam * (s - r); v = (1 - kap) * v + kap * s
        if (t + 1) % T == 0: r = v
        out.append(s)
    out = np.array(out); return (out[-1] - out[steps // 3]) / (steps - steps // 3)
d, kap = 1.39e-4, 1e-3
for lam in (1.75e-3, 1.01e-2):
    print(f"lam={lam:.2e}: linear-model rate for T=100/1000/5000/20000:",
          ["%.2e" % linear(d, lam, kap, T) for T in (100, 1000, 5000, 20000)],
          " closed form:", ["%.2e" % ((d / lam) * (1 - np.exp(-kap * T)) / T) for T in (100, 1000, 5000, 20000)])
# toy internals
def toy(steps, a, w, kap, T, N=64, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.standard_normal((N, dim)); P /= np.linalg.norm(P, axis=1, keepdims=True)
    PT = P.copy(); G = PT @ PT.T; off = ~np.eye(N, dtype=bool); rec = []
    for t in range(steps):
        m = P.mean(0); m /= np.linalg.norm(m)
        P = P + a * (m[None, :] - P) - w * (4.0 / N) * ((P @ P.T - G) @ P); P /= np.linalg.norm(P, axis=1, keepdims=True)
        PT = (1 - kap) * PT + kap * P; PTn = PT / np.linalg.norm(PT, axis=1, keepdims=True)
        if (t + 1) % T == 0: G = PTn @ PTn.T
        if t % 5000 == 0: rec.append((t, (P @ P.T)[off].mean(), (PTn @ PTn.T)[off].mean(), G[off].mean(), np.linalg.norm(PT, axis=1).mean()))
    return rec
print("\ntoy internals (w=.002, T=100): t, s_student, s_teacher, s_reference, mean |EMA feature| (pre-normalisation)")
for row in toy(60000, 2e-4, 0.002, 1e-3, 100): print("  %6d  %.4f  %.4f  %.4f  %.3f" % row)
