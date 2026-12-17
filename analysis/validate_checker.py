"""Run the stability checker on every logged run and compare with outcomes. Usage (from the repo root): python3 -I analysis/validate_checker.py"""
import io, contextlib, runpy, re, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "checker"))
from stability_checker import Config, check, format_report
with contextlib.redirect_stdout(io.StringIO()):
    G = runpy.run_path(os.path.join(HERE, "baselines.py"))
D, runs = G["D"], G["runs"]
TAU = lambda n: 0.06 if (n.startswith("T6") or "_t0.06" in n) else 0.05 if n.startswith("T5") else \
      (float(re.search(r"W_t([\d.]+)", n)[1]) if n.startswith("W_t") else 0.04)
from collections import Counter
cnt = Counter(); core = Counter()
for n, x, xs, ref, healthy, near, b in D:
    tau = TAU(n); m = 1 - x * (1 - b)
    r = check(Config(m=m, beta=b, tau_t=tau))
    cat = "NEAR" if "near boundary" in r.verdict else r.verdict.split(" (")[0].split(" at")[0]
    cnt[(cat, healthy)] += 1
    if (cat in ("STABLE", "NEAR")) != healthy: print(f"  mismatch: {n:<26} x={x:.2f} x*={xs:.2f} x/x*={x/xs:.2f} beta={b} -> {cat}, healthy={healthy}, nproto={G['final'](runs[n])['nproto']} N0={ref:.0f}")
    core[((x > xs), healthy, b >= 0.97)] += 1
print("== m-beta runs:", len(D))
print("  core verdict (x > x*) vs outcome, in scope (beta >= .97):",
      sum(v for (p, h, s), v in core.items() if s and p == h), "/", sum(v for (p, h, s), v in core.items() if s))
print("  checker categories (incl. empirical bands) vs outcome:")
for cat in ("STABLE", "NEAR", "AT RISK", "UNSTABLE"):
    print(f"    {cat:<9} healthy {cnt[(cat, True)]:>3}   not healthy {cnt[(cat, False)]:>3}")
print("\n== recipe runs (schedules): predicted crossover vs observed onset (nproto >= 20 for good)")
for m_ in (0.996, 0.997, 0.998, 0.999):
    r = check(Config(m=m_, beta=0.996, tau_t=0.04, tau_t_end=0.07, warmup_epochs=30, beta_schedule="cosine", epochs=100))
    obs = []
    for n in (f"R_m{m_}", f"R_m{m_}_seed1"):
        if n in runs:
            d = {e: v["nproto"] for e, v in runs[n]["ep"].items()}
            obs.append(next(e for e in sorted(d) if all(d[k] >= 20 for k in d if k >= e)))
    print(f"  m={m_}: verdict {r.verdict.split(':')[0]:<20} crossover ep {r.crossover_epoch:5.1f}   observed onsets {obs}")
print("\n== batch scale-up from (batch 64, beta .996, m .9), DINO recipe")
outc = {8: "healthy (.858)", 16: "partial 12 ep, recovered (.810)", 24: "dominant, NaN (.283)", 32: "dominant x2 (.301/.301)"}
for k in (8, 16, 24, 32):
    r = check(Config(m=0.9, beta=0.996, tau_t=0.04, tau_t_end=0.07, warmup_epochs=30, beta_schedule="cosine", epochs=100,
                     batch_scale=k, scale_rule="ema"))
    print(f"  x{k:<3} EMA rule: {r.verdict.split(' [')[0]:<55} observed: {outc[k]}")
r = check(Config(m=0.9, beta=0.996, tau_t=0.04, tau_t_end=0.07, warmup_epochs=30, beta_schedule="cosine", epochs=100,
                 batch_scale=32, scale_rule="ema+centring"))
print(f"  x32  ours:     {r.verdict.split(' [')[0]:<55} observed: healthy x2 (.834/.836)")
print("\n== example report (x32 under the EMA rule)")
print(format_report(check(Config(m=0.9, beta=0.996, tau_t=0.04, tau_t_end=0.07, warmup_epochs=30, beta_schedule="cosine",
                                 epochs=100, batch_scale=32, scale_rule="ema"))))
