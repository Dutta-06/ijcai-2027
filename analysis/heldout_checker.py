"""Held-out scoring of the stability checker on batches 12-17 (runs NOT used to build or tune it). Post hoc.
Outcome = final label healthy (H) or not, with each batch's pre-registered cut-off. Usage (from the repo root): python3 -I analysis/heldout_checker.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "checker"))
from stability_checker import Config, check
B96 = 0.996; B16 = round(0.996 ** 16, 8)
REC = dict(tau_t=0.04, tau_t_end=0.07, warmup_epochs=30, beta_schedule="cosine", epochs=100)   # CIFAR DINO recipe
# (batch, name, Config, healthy?)
R = [
 ("B12", "ViT-S(m) tau.04 x4.0 s0", Config(m=0.984, beta=B96, tau_t=0.04), True),
 ("B12", "ViT-S(m) tau.04 x1.25 s1", Config(m=0.995, beta=B96, tau_t=0.04), False),
 ("B12", "ViT-S(m) tau.04 x4.0 s1", Config(m=0.984, beta=B96, tau_t=0.04), True),
 ("B12", "SK tau.10 s1", Config(normalizer="sinkhorn", tau_t=0.10), False),
 ("B12", "SK tau.04 s1", Config(normalizer="sinkhorn", tau_t=0.04), True),
 ("B12", "SK tau.07 s1", Config(normalizer="sinkhorn", tau_t=0.07), True),
 ("B13", "ViT-S tau.04 x4.0 s1", Config(m=0.984, beta=B96, tau_t=0.04), True),
 ("B13", "ViT-S tau.04 x0.75 s1", Config(m=0.997, beta=B96, tau_t=0.04), False),
 ("B13", "ViT-S tau.04 x2.5 s1", Config(m=0.99, beta=B96, tau_t=0.04), True),
 ("B13", "ViT-S tau.06 x2.5 s1", Config(m=0.99, beta=B96, tau_t=0.06), True),
 ("B13", "ViT-S tau.06 x0.4 s1", Config(m=0.9984, beta=B96, tau_t=0.06), False),
 ("B13", "ViT-S tau.06 x0.85 s1", Config(m=0.9966, beta=B96, tau_t=0.06), True),
 ("B13", "CIFAR 16x EMA rule s1", Config(m=0.9, beta=B96, batch_scale=16, scale_rule="ema", **REC), True),
 ("B13", "CIFAR 16x ours s0", Config(m=0.9, beta=B96, batch_scale=16, scale_rule="ema+centring", **REC), True),
 ("B13", "CIFAR 8x EMA rule s1", Config(m=0.9, beta=B96, batch_scale=8, scale_rule="ema", **REC), True),
 ("B14", "ViT-B 16x ours (m.99 base) s0", Config(m=0.85145777, beta=B16, tau_t=0.04), True),
 ("B14", "ViT-B 16x ours (m.99 base) s1", Config(m=0.85145777, beta=B16, tau_t=0.04), False),
 ("B14", "ViT-B 16x EMA (m.99 base) s0", Config(m=0.99, beta=B16, tau_t=0.04), False),
 ("B14", "ViT-B 16x EMA (m.99 base) s1", Config(m=0.99, beta=B16, tau_t=0.04), False),
 ("B14", "ViT-B 1x ref", Config(m=0.99, beta=B96, tau_t=0.04), True),
 ("B14", "ViT-B 16x ours (DINO def) s0", Config(m=0.9 ** 16, beta=B16, tau_t=0.04), True),
 ("B14", "ViT-B 16x EMA (DINO def) s0", Config(m=0.9, beta=B16, tau_t=0.04), False),
 ("B14", "ViT-B 16x ours (DINO def) s1", Config(m=0.9 ** 16, beta=B16, tau_t=0.04), True),
 ("B14", "ViT-B 16x EMA (DINO def) s1", Config(m=0.9, beta=B16, tau_t=0.04), False),
 ("B15", "CIFAR 16x ours s1", Config(m=0.9, beta=B96, batch_scale=16, scale_rule="ema+centring", **REC), True),
 ("B15", "SK tau.085 s0", Config(normalizer="sinkhorn", tau_t=0.085), False),
 ("B15", "SK tau.085 s1", Config(normalizer="sinkhorn", tau_t=0.085), False),
 ("B16", "ViT-S tau.04 x2.5 30ep", Config(m=0.99, beta=B96, tau_t=0.04, epochs=30), True),
 ("B16", "ViT-S tau.04 x0.75 30ep", Config(m=0.997, beta=B96, tau_t=0.04, epochs=30), False),
 ("B16", "SK tau.04 30ep", Config(normalizer="sinkhorn", tau_t=0.04, epochs=30), True),
 ("B17", "ViT-S 16x ours AdamW", Config(m=0.9 ** 16, beta=B16, tau_t=0.04), True),
 ("B17", "ViT-S 16x ours LAMB", Config(m=0.9 ** 16, beta=B16, tau_t=0.04), True),
 ("B17", "ViT-S 16x EMA AdamW", Config(m=0.9, beta=B16, tau_t=0.04), False),
 ("B17", "ViT-S 16x EMA LAMB", Config(m=0.9, beta=B16, tau_t=0.04), False),
]
def cat(r):
    v = r.verdict
    if v.startswith("STABLE (no centring loop)"):          # SK: the temperature band decides
        return "UNSTABLE" if "never escape" in r.temp_band else ("NEAR" if "slowly" in r.temp_band else "STABLE")
    if "near boundary" in v: return "NEAR"
    return v.split(" (")[0].split(" at")[0]
from collections import Counter
cnt = Counter(); miss = []; rows = []
for b, n, c, h in R:
    r = check(c); k = cat(r); cnt[(k, h)] += 1; rows.append((b, n, r.x0, r.xstar0, k, h))
    if k in ("STABLE", "NEAR", "UNSTABLE") and (k != "UNSTABLE") != h: miss.append((b, n, k, h))
print(f"{'batch':5} {'run':34} {'x0':>7} {'x*':>5} {'checker':9} outcome")
for b, n, x, xs, k, h in rows: print(f"{b:5} {n:34} {x:7.2f} {xs:5.2f} {k:9} {'H' if h else 'not H'}")
print("\nchecker category vs outcome (held-out, batches 12-17):")
for k in ("STABLE", "NEAR", "AT RISK", "UNSTABLE"):
    print(f"  {k:9} healthy {cnt[(k, True)]:>2}   not healthy {cnt[(k, False)]:>2}")
dec = sum(v for (k, h), v in cnt.items() if k in ("STABLE", "NEAR", "UNSTABLE"))
ok = dec - len(miss)
print(f"decisive verdicts (STABLE/NEAR/UNSTABLE): {ok}/{dec} correct; misses: {miss}")
print(f"STABLE+UNSTABLE only: {sum(cnt[(k, h)] for k, h in (('STABLE', True), ('UNSTABLE', False)))}/"
      f"{sum(cnt[(k, h)] for k in ('STABLE', 'UNSTABLE') for h in (True, False))} correct")
# simple rules on the centring runs, thresholds FIXED from the 148 training runs (no refitting)
C = [(b, n, c, h) for b, n, c, h in R if c.normalizer == "centering"]
def xm(c): r = check(c); return r.x0, r.xstar0, r.m
rules = {"plain x > x* (no bands)": lambda c: xm(c)[0] > xm(c)[1],
         "DINO default (m <= .9)": lambda c: xm(c)[2] <= 0.9 + 1e-9,
         "centre faster than teacher (x > 1)": lambda c: xm(c)[0] > 1,
         "m threshold fixed from training (< .9942)": lambda c: xm(c)[2] < 0.9942,
         "x threshold fixed from training (> 1.5)": lambda c: xm(c)[0] > 1.5}
print(f"\nsimple rules on the {len(C)} held-out centring runs (thresholds from the 148 training runs, not refitted):")
for k_, f in rules.items():
    print(f"  {k_:44} {sum(f(c) == h for _, _, c, h in C):>2}/{len(C)}")
ck = [(cat(check(c)), h) for _, _, c, h in C]
print(f"  {'checker (AT RISK counted as predicting not-H)':44} {sum((k in ('STABLE', 'NEAR')) == h for k, h in ck):>2}/{len(C)}")
