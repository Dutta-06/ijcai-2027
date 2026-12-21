"""Prediction accuracy under a label that does not use x: within each setting (backbone, data, beta, tau_t), runs are split at the
Otsu threshold of log(prototypes in use) when the counts span more than a factor 3; dominant or uniform runs are never healthy.
Run from dino/."""
import io, contextlib, runpy, numpy as np, collections, re, sys
sys.path.insert(0, "/home/user/ijcai-2027/checker")
from stability_checker import momentum_bound
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py")
D, runs, final = G["D"], G["runs"], G["final"]
def setting(n): return re.sub(r"_x[\d.]+|_m[\d.]+|_seed\d", "", n)
def otsu(v):
    v = np.sort(v); best = (None, -1)
    for i in range(1, len(v)):
        a, c = v[:i], v[i:]; w = len(a) * len(c) * (a.mean() - c.mean()) ** 2
        if w > best[1]: best = ((v[i - 1] + v[i]) / 2, w)
    return best[0]
groups = collections.defaultdict(list)
for d in D: groups[(setting(d[0]), d[6], d[2])].append(d)
lab = {}
for g, rs in groups.items():
    lv = np.log([max(final(runs[r[0]])["nproto"], 1) for r in rs])
    thr = otsu(lv) if len(rs) >= 3 and lv.max() - lv.min() > np.log(3) else None
    for r in rs:
        f = final(runs[r[0]]); lab[r[0]] = f["top"] < .9 and f["Hind"] <= .8 and (thr is None or np.log(max(f["nproto"], 1)) > thr)
y = np.array([lab[d[0]] for d in D])
X = lambda b, xs: momentum_bound(round(b, 8), round(xs + 1, 8), 0.9)
print(f"x-blind label: {y.sum()} of {len(y)} healthy; agrees with the relative label on {np.mean(y == np.array([d[4] for d in D])):.3f}")
for nm, p in (("Eq. (1) x > x*", [d[1] > d[2] for d in D]), ("x > X", [d[1] > X(d[6], d[2]) for d in D]),
              ("DINO default m <= .9", [1 - d[1] * (1 - d[6]) <= 0.9 + 1e-9 for d in D]), ("x > 1", [d[1] > 1 for d in D])):
    print(f"  {nm:22s} {np.mean(np.array(p) == y):.3f}")
def loo(v):
    ok = 0
    for i in range(len(v)):
        m = np.arange(len(v)) != i; best = (-1, None, None)
        for c in np.unique(v[m]):
            for s in (1, -1):
                sc = ((s * v[m] >= s * c) == y[m]).sum()
                if sc > best[0]: best = (sc, c, s)
        ok += int((best[2] * v[i] >= best[2] * best[1]) == y[i])
    return ok / len(v)
for nm, v in (("threshold on m (LOO)", np.array([1 - d[1] * (1 - d[6]) for d in D])), ("threshold on x (LOO)", np.array([d[1] for d in D])),
              ("threshold on x/x* (LOO)", np.array([d[1] / d[2] for d in D]))):
    print(f"  {nm:22s} {loo(v):.3f}")
