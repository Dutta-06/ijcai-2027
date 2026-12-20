"""Score the derived (momentum, worst-case) bound on every centring run with a constant teacher momentum,
against Eq. (1), the discrete bound and the calibrated 1.35 margin. Run from the dino/ folder."""
import sys, re, io, contextlib, runpy, functools
sys.path.insert(0, "../margin")
import numpy as np
from fastbound import robust
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py")
D, runs, final = G["D"], G["runs"], G["final"]

@functools.lru_cache(None)
def X(beta, r, b1=0.9): return robust(round(beta, 6), round(r, 6), b1)[0]

rows = []   # (set, name, beta, x, xstar, healthy)
for n, x, xs, ref, h, near, b in D: rows.append(("boundary", n, b, x, xs, bool(h)))
# margin sweep B21 (not part of the 148)
EP = re.compile(r"\[gpu\d\] (B21_F_\S+) ep(\d+) loss=\S+ Hind=(\S+) Hmean=\S+ nproto=(\d+) top=(\S+)")
sw = {}
for m in EP.finditer(open("kaggle_b21_stdout.txt").read()): sw.setdefault(m[1], {})[int(m[2])] = (float(m[3]), int(m[4]), float(m[5]))
fin = {n: e[max(e)] for n, e in sw.items()}
refs = {"0.938": fin["B21_F_b0.938_r3.0"][1], "0.880": fin["B21_F_b0.880_r3.0"][1], "0.95": 121}
for n, (hind, npr, top) in sorted(fin.items()):
    m = re.fullmatch(r"B21_F_b([\d.]+)_r([\d.]+)(?:_seed\d)?", n); tag, ratio = m[1], float(m[2])
    if ratio == 3.0: continue                       # the reference runs themselves
    beta = {"0.938": 0.996 ** 16, "0.880": 0.996 ** 32, "0.95": 0.95}[tag]
    h = top < 0.9 and hind <= 0.8 and npr >= 0.4 * refs[tag]
    rows.append(("sweep", n, beta, 1.5 * ratio, 1.5, h))

def preds(beta, x, xs):
    r = xs + 1
    return {"Eq.(1)  x > x*": x > xs, "discrete  x > x*/beta": x > xs / beta,
            "calibrated  1.35 x* if 1-beta>.03": x > (1.35 * xs if 1 - beta > 0.03 else xs),
            "derived  x > X(beta; b1=.9)": x > X(beta, r)}
names = list(preds(0.99, 2.0, 1.5))
def score(sel, title):
    S = [r for r in rows if sel(r)]
    print(f"\n{title}: n = {len(S)} ({sum(r[5] for r in S)} healthy)")
    for nm in names:
        ok = [preds(r[2], r[3], r[4])[nm] == r[5] for r in S]
        print(f"  {nm:36s} {sum(ok):3d}/{len(S)} = {np.mean(ok):.3f}")
score(lambda r: r[0] == "boundary", "148 boundary runs")
score(lambda r: r[0] == "boundary" and 1 - r[2] <= 0.03, "  slow teacher (1-beta <= .03)")
score(lambda r: r[0] == "boundary" and 1 - r[2] > 0.03, "  fast teacher (1-beta > .03)")
score(lambda r: r[0] == "sweep", "margin sweep B21 (not in the 148)")
score(lambda r: 1 - r[2] > 0.03, "all fast-teacher runs (boundary + sweep)")
print("\nfast-teacher runs in detail (x/x*, derived bound X/x*, outcome):")
for s, n, b, x, xs, h in sorted([r for r in rows if 1 - r[2] > 0.03], key=lambda r: (round(r[2], 3), r[3])):
    Xb = X(b, xs + 1) / xs; p = preds(b, x, xs)
    print(f"  {s:8s} {n:28s} beta={b:.3f} x/x*={x / xs:5.2f}  X/x*={Xb:5.3f}  {'H' if h else 'not H':5s}  "
          f"eq1 {'ok ' if p[names[0]] == h else 'MISS'} calib {'ok ' if p[names[2]] == h else 'MISS'} derived {'ok ' if p[names[3]] == h else 'MISS'}")
