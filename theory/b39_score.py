"""B39: S1 as registered (first-order regression of the student's step on its error after the kick) and raw trace summaries."""
import sys, re, json, numpy as np
R = 2.5; PRE = int(sys.argv[2]) if len(sys.argv) > 2 else 200; DELTA = 0.016; LO = 20 if PRE > 40 else 5
import re as _re
def beta_of(name): b = float(_re.search(r"_b([0-9.]+)_", name).group(1)); return round(0.996 ** 16, 8) if abs(b - 0.938) < 1e-6 else b
for l in open(sys.argv[1]):
    if " KICKRAW " not in l: continue
    name = re.search(r"KICKRAW (\S+)", l).group(1); d = json.loads(l[l.index("{"):])
    u, v, c = map(np.array, (d["u"], d["v"], d["c"])); beta = beta_of(name)
    cu = np.concatenate([[c[0]], c[:-1]]); cu[PRE] += DELTA          # centre used at each step (logged after the update; kick added before step PRE)
    n = min(len(u), len(v), len(cu)); u, v, cu = u[:n], v[:n], cu[:n]; e = R * (v - cu) - u
    print(f"\n{name}: beta {beta}, 1-beta {1 - beta:.3f}, {n - PRE} post-kick steps; pre-kick sd(u) {u[LO:PRE].std():.5f}, sd of one-step du {np.diff(u[LO:PRE]).std():.5f}")
    print(f"   u: pre-kick mean {u[LO:PRE].mean():+.5f}; mean over post-kick steps 0-9 {u[PRE:PRE+10].mean():+.5f}, 10-29 {u[PRE+10:PRE+30].mean():+.5f}, 30-59 {u[PRE+30:PRE+60].mean():+.5f}, 60-99 {u[PRE+60:PRE+100].mean():+.5f}, 100-199 {u[PRE+100:PRE+200].mean():+.5f}   (target shift -r delta = {-R * DELTA:+.4f} at the kick, decaying as the centre relaxes)")
    print(f"   r(v-c): pre-kick mean {(R * (v - cu))[20:PRE].mean():+.5f}; post-kick step 0 {R * (v - cu)[PRE]:+.5f}, steps 10-29 {(R * (v - cu))[PRE+10:PRE+30].mean():+.5f}, 60-99 {(R * (v - cu))[PRE+60:PRE+100].mean():+.5f}")
    for N in (20, 50, 100, 200, 300):
        if PRE + N + 1 > n: continue
        y = u[PRE + 1:PRE + N + 1] - u[PRE:PRE + N]; A = np.stack([e[PRE:PRE + N], np.ones(N)], 1)
        co, res, *_ = np.linalg.lstsq(A, y, rcond=None); yh = A @ co
        se = np.sqrt(((y - yh) ** 2).sum() / (N - 2) / ((A[:, 0] - A[:, 0].mean()) ** 2).sum())
        print(f"   S1 fit over the first {N:3d} steps: g_s = {co[0]:+.4f} (s.e. {se:.4f}) = {co[0] / (1 - beta):+.1f} x (1-beta); needs >= {10 * (1 - beta):.3f}: {'HOLDS' if co[0] >= 10 * (1 - beta) else 'FAILS'}")
