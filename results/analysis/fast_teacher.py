import runpy, io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py")
D = G["D"]
x = np.array([d[1] for d in D]); xs = np.array([d[2] for d in D]); h = np.array([d[4] for d in D]); b = np.array([d[6] for d in D])
fast = (1 - b) > 0.03
print("boundary runs", len(D), "fast-teacher", fast.sum(), "betas among fast", sorted(set(b[fast])))
for nm, pred in (("Eq.(1) x > x*", x > xs), ("discrete x > x*/beta", x > xs / b), ("checker margin x > 1.35 x*", x > 1.35 * xs)):
    print(f"{nm:28s} all {((pred == h).mean()):.3f}   slow {((pred == h)[~fast].mean()):.3f} (n={(~fast).sum()})   fast {((pred == h)[fast].mean()):.3f} (n={fast.sum()}, right {int((pred == h)[fast].sum())})")
