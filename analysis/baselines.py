"""Baselines for the paper: (1) uniform-collapse threshold rules, (2) early-training diagnostics vs the zero-training
m-beta formula. Reads the Kaggle logs in ../results/logs. Usage: python3 -I analysis/baselines.py"""
import re, glob, math, json, itertools, os
LOGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "logs")
import numpy as np
EP = re.compile(r"\[gpu\d\] (\S+) ep(\d+) loss=\S+ Hind=(\S+) Hmean=(\S+) nproto=(\d+) top=(\S+)")
DN = re.compile(r"DONE (\S+) knn=(\S+).*?rho_init\(bb/z\)=(\S+)/(\S+) rho_end\(bb/z\)=(\S+)/(\S+)")
LOGS = ["kaggle_full_stdout.txt", "kaggle_followup_stdout.txt", "kaggle_b1_stdout.txt", "kaggle_b2_stdout.txt",
        "kaggle_b3_stdout.txt", "kaggle_b4a_stdout.txt", "kaggle_b4b_stdout.txt", "kaggle_b5a_stdout.txt", "kaggle_b5b_stdout.txt", "kaggle_b6a_stdout.txt", "kaggle_b6b_stdout.txt", "kaggle_b7_stdout.txt", "kaggle_b8a_stdout.txt", "kaggle_b8b_stdout.txt"]
runs = {}
for f in LOGS:
    try: txt = open(os.path.join(LOGDIR, f)).read()
    except FileNotFoundError: continue
    for m in EP.finditer(txt):
        r = runs.setdefault(m[1], dict(ep={}, log=f))
        r["ep"][int(m[2])] = dict(Hind=float(m[3]), Hmean=float(m[4]), nproto=int(m[5]), top=float(m[6]))
    for m in DN.finditer(txt):
        if m[1] in runs: runs[m[1]].update(knn=float(m[2]), rho0=float(m[4]), rhoE=float(m[6]))
def final(r): return r["ep"][max(r["ep"])]
def esc(r): return min(e["Hind"] for e in r["ep"].values()) < 0.9

# ---------- (1) uniform-collapse threshold: m = .9, constant tau_t ----------
U = []   # (name, setting, tau_t, tau_s, escaped, epochs)
for n, r in runs.items():
    m = None
    if (m := re.fullmatch(r"(L_)?RA_s([\d.]+)_t([\d.]+)", n)): U.append((n, f"r18 c10 smin{m[2]}", float(m[3]), 0.1))
    elif (m := re.fullmatch(r"SK_b[\d.]+_t([\d.]+)", n)): U.append((n, "r18 c10 smin0.4", float(m[1]), 0.1))
    elif (m := re.fullmatch(r"S_ts([\d.]+)_r([\d.]+)", n)): U.append((n, "r18 c10 smin0.4", float(m[1]) * float(m[2]), float(m[1])))
    elif (m := re.fullmatch(r"([VCT])_RA_t([\d.]+)", n)): U.append((n, {"V": "vit c10", "C": "r18 c100", "T": "vit64 tin"}[m[1]], float(m[2]), 0.1))
    elif (m := re.fullmatch(r"A_(strong|weak)_t([\d.]+)", n)): U.append((n, f"r18 c10 {m[1]}", float(m[2]), 0.1))
rho = {}
for n, s, t, ts in U:
    r = runs[n]
    if "rho0" not in r: continue
    d = rho.setdefault(s, dict(rho0=r["rho0"], rhoE=0.0)); d["rho0"] = min(d["rho0"], r["rho0"])
    if esc(r): d["rhoE"] = max(d["rhoE"], r["rhoE"])
rho["r18 c10 smin0.14"] = rho.get("r18 c10 smin0.14", rho["r18 c10 smin0.4"])
rules = {"DINO heuristic (tau_t <= 0.06)": lambda s, t, ts: t <= 0.06 + 1e-9,
         "naive (tau_t < tau_s, rho = 1)": lambda s, t, ts: t < ts,
         "rho_init_z x tau_s": lambda s, t, ts: t < rho[s]["rho0"] * ts,
         "rho_end_z x tau_s": lambda s, t, ts: t < rho[s]["rhoE"] * ts}
print("== (1) uniform-collapse threshold: %d runs, settings:" % len(U))
for s, d in sorted(rho.items()): print(f"   {s:<18} rho_init_z={d['rho0']:.3f} rho_end_z={d['rhoE']:.3f}  -> threshold {d['rho0']*0.1:.4f}-{d['rhoE']*0.1:.4f} (tau_s .1)")
for rn, f in rules.items():
    ok = [(f(s, t, ts) == esc(runs[n]), n) for n, s, t, ts in U]
    print(f"   {rn:<34} {sum(o for o, _ in ok):2d}/{len(ok)}   misses: {', '.join(n for o, n in ok if not o)}")
# interval rule
inside = [n for n, s, t, ts in U if rho[s]["rho0"] * ts <= t <= rho[s]["rhoE"] * ts]
outside = [(n, s, t, ts) for n, s, t, ts in U if n not in inside]
ok = sum((t < rho[s]["rho0"] * ts) == esc(runs[n]) for n, s, t, ts in outside)
print(f"   interval rule: {ok}/{len(outside)} correct outside [rho_init, rho_end]*tau_s; {len(inside)} runs fall inside (undecided): {', '.join(inside)}")

# ---------- (2) m-beta boundary: zero-training formula vs early diagnostics ----------
REF = {(0.99, .04): 353, (0.996, .04): 426, (0.999, .04): 501, (0.98, .04): 240, (0.97, .04): 160, (0.95, .04): 121,
       (0.996, .05): 458, (0.99, .06): 808, (0.996, .06): 660, (0.99, .07): 1016, (0.99, .03): 167}
D = []   # (name, x, xstar, ref, label_healthy, near)
for n, r in runs.items():
    if n.startswith(("KICK", "R_", "T_RA")): continue
    b = t = x = None; ref = None
    if (m := re.fullmatch(r"(?:S_)?RB_b([\d.]+)_m([\d.]+)(?:_seed\d)?", n)): b, t = float(m[1]), .04; x = (1 - float(m[2])) / (1 - b)
    elif (m := re.fullmatch(r"(?:PD|T4|T5|T6|L)_b([\d.]+)_x([\d.]+)(?:_seed\d)?", n)):
        b, x = float(m[1]), float(m[2]); t = {"T5": .05, "T6": .06}.get(n[:2], .04)
    elif (m := re.fullmatch(r"F_b([\d.]+)_x([\d.]+)(?:_seed\d)?", n)): b, x, t = float(m[1]), float(m[2]), .04
    elif (m := re.fullmatch(r"W_t([\d.]+)_x([\d.]+)(?:_seed\d)?", n)): b, t, x = .99, float(m[1]), float(m[2])
    elif (m := re.fullmatch(r"K(\d+)_x([\d.]+)", n)): b, t, x = .996, .04, float(m[2]); ref = 0.4 * final(runs[f"K{m[1]}_x4.0"])["nproto"]
    elif (m := re.fullmatch(r"([VC])_PD_x([\d.]+)", n)): b, t, x = .996, .04, float(m[2]); ref = 0.4 * final(runs[f"{m[1]}_PD_x4.0"])["nproto"]
    elif (m := re.fullmatch(r"T_PD_x([\d.]+)(?:_seed\d)?", n)): b, t, x = .996, .04, float(m[1]); ref = 0.4 * final(runs["T_PD_x4.0"])["nproto"]
    elif (m := re.fullmatch(r"T_t0.06_x([\d.]+)", n)): b, t, x = .996, .06, float(m[1]); ref = 0.4 * final(runs["T_t0.06_x2.5"])["nproto"]
    elif (m := re.fullmatch(r"I_PD_x([\d.]+)(?:_seed\d)?", n)): b, t, x = .996, .04, float(m[1]); ref = 0.4 * final(runs["I_PD_x4.0"])["nproto"]
    elif (m := re.fullmatch(r"I_t0.06_x([\d.]+)", n)): b, t, x = .996, .06, float(m[1]); ref = 0.4 * final(runs["I_t0.06_x2.5"])["nproto"]
    elif n.startswith("BS512"): b, t = .996, .04; x = {"BS512_betaonly": 1.25, "BS512_both": 2.49, "BS512_none": 2.5}[n.split("_seed")[0]]; ref = 0.4 * 324
    else: continue
    if ref is None: ref = 0.4 * REF[(b, t)]
    xs = 0.1 / t - 1; fe = final(r)
    healthy = fe["top"] < 0.9 and fe["Hind"] <= 0.8 and fe["nproto"] >= ref
    D.append((n, x, xs, ref, healthy, abs(x - xs) / xs < 0.4, b))
print(f"\n== (2) m-beta boundary: {len(D)} runs ({sum(d[4] for d in D)} healthy). beta .95 runs flagged (outside the stated scope kappa <= .03)")
def acc(pred, sub): return sum(p == d[4] for p, d in zip(pred, sub)), len(sub)
for lab, sub in [("all", D), ("in scope (beta >= .97)", [d for d in D if d[6] >= 0.97]), ("near boundary |x-x*|/x* < .4, in scope", [d for d in D if d[5] and d[6] >= 0.97])]:
    a, k = acc([d[1] > d[2] for d in sub], sub)
    print(f"\n  subset: {lab}: n={k}\n    formula x > x* (0 epochs of training): {a}/{k} = {a/k:.2f}")
    for ep_k in (1, 2, 3, 5, 10):
        rows = [(d, runs[d[0]]["ep"].get(ep_k)) for d in sub]
        if any(e is None for _, e in rows): continue
        for feat in ("nproto", "Hmean", "Hind", "top", "nproto/ref"):
            v = np.array([e["nproto"] / (d[3] / 0.4) if feat == "nproto/ref" else e[feat] for d, e in rows]); y = np.array([d[4] for d, _ in rows])
            best = 0; loo = 0
            cand = np.unique(v)
            def fit(vv, yy):
                bb = (0, None, None)
                for c in np.unique(vv):
                    for sgn in (1, -1):
                        p = (sgn * vv >= sgn * c); s_ = (p == yy).sum()
                        if s_ > bb[0]: bb = (s_, c, sgn)
                return bb
            best = fit(v, y)[0]
            for i in range(len(v)):
                mask = np.arange(len(v)) != i; _, c, sgn = fit(v[mask], y[mask]); loo += int((sgn * v[i] >= sgn * c) == y[i])
            print(f"    epoch {ep_k:>2} {feat:<10}: best-threshold (in-sample) {best}/{k} = {best/k:.2f}   leave-one-out {loo}/{k} = {loo/k:.2f}")
