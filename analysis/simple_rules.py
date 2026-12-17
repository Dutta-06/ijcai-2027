"""Checker's core m-beta verdict (x > x*) vs simple parameter-only rules, on the same logged runs that
validate_checker.py uses. Post hoc, not pre-registered. Usage (from the repo root): python3 -I analysis/simple_rules.py"""
import io, contextlib, runpy, re, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "checker"))
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(os.path.join(HERE, "baselines.py"))
D = G["D"]
TAU = lambda n: 0.06 if (n.startswith("T6") or "_t0.06" in n) else 0.05 if n.startswith("T5") else \
      (float(re.search(r"W_t([\d.]+)", n)[1]) if n.startswith("W_t") else 0.04)
rows = []
for n, x, xs, ref, healthy, near, b in D:
    m = 1 - x * (1 - b)
    rows.append(dict(n=n, x=x, xs=xs, m=m, b=b, tau=TAU(n), h=bool(healthy), near=bool(near), scope=b >= 0.97))

def best_thr(rs, key, sign):
    """Best single threshold on rs[key] (in-sample) and its leave-one-out accuracy."""
    vals = sorted(set(r[key] for r in rs)); cands = [-1e9] + [(a + c) / 2 for a, c in zip(vals, vals[1:])] + [1e9]
    acc = lambda t, S: sum(((r[key] > t) if sign > 0 else (r[key] < t)) == r["h"] for r in S)
    t_best = max(cands, key=lambda t: acc(t, rs))
    loo = 0
    for i, r in enumerate(rs):
        S = rs[:i] + rs[i + 1:]; t = max(cands, key=lambda t: acc(t, S))
        loo += (((r[key] > t) if sign > 0 else (r[key] < t)) == r["h"])
    return acc(t_best, rs), loo, t_best

def report(rs, label):
    N = len(rs); nh = sum(r["h"] for r in rs)
    print(f"\n== {label}: n={N} ({nh} healthy, {N - nh} not); tau_t values {sorted(set(r['tau'] for r in rs))}")
    fixed = {
        "majority class": lambda r: nh >= N - nh,
        "DINO default centre momentum (m <= .9)": lambda r: r["m"] <= 0.9 + 1e-9,
        "centre faster than teacher (x > 1)": lambda r: r["x"] > 1,
        "checker core verdict (x > x*)": lambda r: r["x"] > r["xs"],
    }
    for k, f in fixed.items():
        print(f"  {k:<44} {sum(f(r) == r['h'] for r in rs):>4}/{N} = {sum(f(r) == r['h'] for r in rs) / N:.2f}   (no fitting)")
    for key, sign, name in (("m", -1, "best threshold on m alone"), ("b", +1, "best threshold on beta alone"),
                            ("x", +1, "best threshold on x (ignores temperatures)")):
        ins, loo, t = best_thr(rs, key, sign)
        print(f"  {name:<44} {ins:>4}/{N} = {ins / N:.2f} in-sample (thr {t:.4g}),  LOO {loo / N:.2f}")

report(rows, "all m-beta runs")
report([r for r in rows if r["scope"]], "in scope (beta >= .97)")
report([r for r in rows if r["scope"] and r["near"]], "in scope, near boundary")
report([r for r in rows if r["tau"] != 0.04], "tau_t != .04 only (where x* differs from 1.5)")
