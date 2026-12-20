"""Table-2 scores with the derived momentum margin X(beta; b1 = 0.9) in place of the calibrated 1.35 x* (existing runs only). Run from dino/."""
import sys, io, contextlib, runpy, functools
sys.path.insert(0, "../margin"); sys.path.insert(0, "/home/user/ijcai-2027/checker")
from xscan import momentum_bound
from stability_checker import scaled, tau_t_at
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path("baselines.py"); Hd = runpy.run_path("/home/user/ijcai-2027/analysis/heldout_checker.py")
D = [(n, x, xs, bool(h), bool(near), b) for n, x, xs, ref, h, near, b in G["D"]]
HO = []
for b_, n, c, h in Hd["R"]:
    if c.normalizer != "centering": continue
    beta0, m = scaled(c); t0 = tau_t_at(c, 0.0); HO.append((f"{b_} {n}", (1 - m) / (1 - beta0), c.tau_s / t0 - 1, bool(h), False, beta0))
@functools.lru_cache(None)
def Xb(beta, xs): return momentum_bound(round(beta, 6), xs + 1, 0.9)[0]
def need(x, xs, b, mode):
    if mode == "plain": return xs
    if mode == "discrete": return xs / b
    if mode == "calibrated": return xs * (1.35 if 1 - b > 0.03 else 1.0)
    if mode == "derived": return Xb(round(b, 6), round(xs, 6))
def cat(x, xs, b, mode, band=1.2):
    nd = need(x, xs, b, mode)
    return "STABLE" if x > nd * band else "NEAR" if x > nd else "AT RISK" if x > xs else "UNSTABLE"
def score(S, mode, band=1.2):
    c = [cat(x, xs, b, mode, band) for n, x, xs, h, near, b in S]
    rule = sum((x > need(x, xs, b, mode)) == h for n, x, xs, h, near, b in S)
    chk = sum((k in ("STABLE", "NEAR")) == h for k, (n, x, xs, h, near, b) in zip(c, S))
    conf = [(k, h) for k, (n, x, xs, h, near, b) in zip(c, S) if k in ("STABLE", "UNSTABLE")]
    cok = sum((k == "STABLE") == h for k, h in conf)
    return rule, chk, cok, len(conf), c
close = [d for d in D if d[4] and d[5] >= 0.97]
print(f"runs: all {len(D)}, close to boundary {len(close)}, held-out centring {len(HO)}")
for mode in ("plain", "discrete", "calibrated", "derived"):
    print(f"\n== margin: {mode}")
    for lab, S in (("all 148", D), ("close to boundary", close), ("held-out", HO)):
        rule, chk, cok, nc, c = score(S, mode)
        print(f"  {lab:18s} bare rule x > need: {rule}/{len(S)} = {rule / len(S):.3f} | checker (NEAR healthy, AT RISK not): {chk}/{len(S)} = {chk / len(S):.3f} | confident verdicts: {cok}/{nc} = {cok / max(nc, 1):.3f}")
print("\nheld-out runs, calibrated vs derived category:")
_, _, _, _, cc = score(HO, "calibrated"); _, _, _, _, cd = score(HO, "derived")
for (n, x, xs, h, near, b), a, d in zip(HO, cc, cd):
    print(f"  {n:42s} x/x*={x / xs:6.2f} need(derived)/x*={need(x, xs, b, 'derived') / xs:.3f}  calibrated {a:9s} derived {d:9s} outcome {'H' if h else 'not H'}" + ("   <-- differs" if a != d else ""))
print("\n148 runs whose category differs:")
_, _, _, _, cc = score(D, "calibrated"); _, _, _, _, cd = score(D, "derived")
for (n, x, xs, h, near, b), a, d in zip(D, cc, cd):
    if a != d: print(f"  {n:28s} beta={b:.3f} x/x*={x / xs:5.2f} need/x*={need(x, xs, b, 'derived') / xs:.3f}  calibrated {a:9s} derived {d:9s} outcome {'H' if h else 'not H'}")
print("\nband sensitivity of the derived checker (all / close / held-out), checker score and confident verdicts:")
for band in (1.0, 1.1, 1.15, 1.2, 1.25, 1.3):
    out = []
    for S in (D, close, HO):
        rule, chk, cok, nc, c = score(S, "derived", band); out.append(f"{chk}/{len(S)} conf {cok}/{nc}")
    print(f"  band {band}: " + " | ".join(out))
