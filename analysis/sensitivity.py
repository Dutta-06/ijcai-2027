"""Sensitivity of the m-beta formula's accuracy to the health-criterion thresholds, plus bootstrap CIs.
Re-labels every m-beta run from its final epoch under a grid of thresholds. Usage (from the repo root): python3 -I analysis/sensitivity.py"""
import io, contextlib, runpy, random, os
HERE = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(os.path.join(HERE, "baselines.py"))
D, runs, final = G["D"], G["runs"], G["final"]
def label(n, refcount, f, top_thr, hind_thr):
    fe = final(runs[n])
    return fe["top"] < top_thr and fe["Hind"] <= hind_thr and fe["nproto"] >= f * refcount
def acc(sub, f=0.4, top_thr=0.9, hind_thr=0.8):
    ok = [((x > xs) == label(n, ref / 0.4, f, top_thr, hind_thr)) for n, x, xs, ref, h, near, b in sub]
    return sum(ok), len(ok)
subsets = {"all": D, "in scope (beta>=.97)": [d for d in D if d[6] >= 0.97],
           "near boundary, in scope": [d for d in D if d[5] and d[6] >= 0.97]}
print("== N0 fraction f (healthy iff nproto >= f x reference), top < .9, Hind <= .8")
print(f"{'subset':<26}" + "".join(f"{f:>9}" for f in (0.2, 0.3, 0.4, 0.5, 0.6)))
for k, sub in subsets.items():
    print(f"{k:<26}" + "".join(f"{acc(sub, f)[0]/acc(sub, f)[1]:>9.3f}" for f in (0.2, 0.3, 0.4, 0.5, 0.6)) + f"   (n={len(sub)})")
print("\n== dominance threshold (top) and uniform threshold (Hind), f = .4, in scope")
sub = subsets["in scope (beta>=.97)"]
for top_thr in (0.5, 0.7, 0.9):
    print(f"  top < {top_thr}: " + "  ".join(f"Hind<={h}: {acc(sub, 0.4, top_thr, h)[0]/len(sub):.3f}" for h in (0.6, 0.7, 0.8, 0.9)))
print("\n== absolute N0 instead of relative (nproto >= N), in scope")
for N in (50, 100, 150, 200, 300):
    ok = [((x > xs) == (final(runs[n])["nproto"] >= N and final(runs[n])["top"] < .9 and final(runs[n])["Hind"] <= .8)) for n, x, xs, ref, h, near, b in sub]
    print(f"  N0 = {N:>3}: {sum(ok)/len(ok):.3f}")
print("\n== bootstrap 95% CI of formula accuracy (f = .4), 10000 resamples")
random.seed(0)
for k, s in subsets.items():
    vals = [int((x > xs) == h) for n, x, xs, ref, h, near, b in s]
    bs = sorted(sum(random.choice(vals) for _ in vals) / len(vals) for _ in range(10000))
    print(f"  {k:<26} {sum(vals)/len(vals):.3f}  [{bs[250]:.3f}, {bs[9750]:.3f}]")
print("\n== misclassified runs at f = .4 (in scope)")
for n, x, xs, ref, h, near, b in sub:
    if (x > xs) != h: print(f"  {n:<26} x={x} x*={xs:.2f} nproto={final(runs[n])['nproto']} N0={ref:.0f}")
