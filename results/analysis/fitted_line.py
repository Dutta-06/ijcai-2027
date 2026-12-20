import runpy, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py")
D = G["D"]
x = np.array([d[1] for d in D]); xs = np.array([d[2] for d in D]); h = np.array([d[4] for d in D]); near = np.array([d[5] for d in D])
b_ = np.array([d[6] for d in D]); slow = (1 - b_) <= 0.03
print("n", len(D), "healthy", h.sum(), "distinct x*", sorted(set(np.round(xs, 3))))
print("Eq1 acc", ((x > xs) == h).mean())
# 1) best threshold on x/x* with leave-one-out
q = x / xs
def best_t(qq, hh):
    cands = np.unique(qq); best = None
    for t in np.concatenate([cands, cands * 1.0001]):
        a = ((qq > t) == hh).mean()
        if best is None or a > best[0] + 1e-12: best = (a, t)
    return best
a, t = best_t(q, h); print("best threshold on x/x* (in-sample)", round(t, 3), round(a, 3))
loo = np.mean([((q[i] > best_t(np.delete(q, i), np.delete(h, i))[1]) == h[i]) for i in range(len(q))]); print("LOO", round(loo, 3))
# 2) best line x > a*x* + b (in-sample grid)
best = None
for A in np.arange(0.5, 2.01, 0.02):
    for B in np.arange(-1.0, 1.01, 0.02):
        acc = ((x > A * xs + B) == h).mean()
        if best is None or acc > best[0] + 1e-12: best = (acc, A, B)
print("best line x > a x* + b", [round(v, 3) for v in best])
# how flat is the optimum: all (a,b) within 1 run of best
cnt = []
for A in np.arange(0.5, 2.01, 0.02):
    for B in np.arange(-1.0, 1.01, 0.02):
        if ((x > A * xs + B) == h).sum() >= best[0] * len(x) - 0.5: cnt.append((round(A,2), round(B,2)))
print("ties", len(cnt), cnt[:6], cnt[-3:])
