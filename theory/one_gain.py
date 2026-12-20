"""Does ONE student gain kappa reproduce the measured fast-teacher crossings? (b1 = 0.9, tau_t = .04). Run from dino/."""
import sys, re, io, contextlib, runpy
sys.path.insert(0, "../margin")
import numpy as np
from fastbound import xcrit
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py")
D = G["D"]
rows = [(b, x, xs, bool(h)) for n, x, xs, ref, h, near, b in D if 1 - b > 0.03 - 1e-9]
EP = re.compile(r"\[gpu\d\] (B21_F_\S+) ep(\d+) loss=\S+ Hind=(\S+) Hmean=\S+ nproto=(\d+) top=(\S+)")
sw = {}
for m in EP.finditer(open("kaggle_b21_stdout.txt").read()): sw.setdefault(m[1], {})[int(m[2])] = (float(m[3]), int(m[4]), float(m[5]))
fin = {n: e[max(e)] for n, e in sw.items()}
refs = {"0.938": fin["B21_F_b0.938_r3.0"][1], "0.880": fin["B21_F_b0.880_r3.0"][1], "0.95": 121}
for n, (hind, npr, top) in fin.items():
    m = re.fullmatch(r"B21_F_b([\d.]+)_r([\d.]+)(?:_seed\d)?", n); tag, ratio = m[1], float(m[2])
    if ratio == 3.0: continue
    beta = {"0.938": 0.996 ** 16, "0.880": 0.996 ** 32, "0.95": 0.95}[tag]
    rows.append((beta, 1.5 * ratio, 1.5, top < 0.9 and hind <= 0.8 and npr >= 0.4 * refs[tag]))
print(f"{len(rows)} fast-teacher runs with constant beta ({sum(r[3] for r in rows)} healthy)")
betas = sorted({round(r[0], 4) for r in rows})
ks = np.round(np.concatenate([np.arange(0.05, 0.6, 0.01), np.arange(0.6, 4.01, 0.1)]), 3)
best = []
print("kappa   " + "  ".join(f"b={b:<6}" for b in betas) + "   correct/31")
for k in ks:
    xc = {b: xcrit(b, 2.5, k, 0.9) for b in betas}
    ok = sum((x > xc[round(b, 4)]) == h for b, x, xs, h in rows)
    best.append((ok, k))
    if k in (0.1, 0.15, 0.2, 0.25, 0.28, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0, 2.0, 3.0):
        print(f"{k:<7} " + "  ".join(f"{xc[b] / 1.5:8.3f}" for b in betas) + f"   {ok}/31")
mx = max(o for o, _ in best); good = [k for o, k in best if o == mx]
print(f"best single gain: {mx}/31 correct for kappa in [{min(good)}, {max(good)}]")
print("measured crossings (x/x*): beta .97 below 1.17;  .95 between 1.17 (3 seeds not healthy) / 1.25 (partial) and 1.33;  .938 between 1.15 and 1.3 (count doubles by 1.45);  .88 between 1.45 and 1.6")
