"""Score B11 (Gram anchoring in a real network) against the pre-registration in FINDINGS B11.
usage: python3 gram_b11_analyze.py STDOUT_LOG
Parses TRAJ / DONE / CAL lines; estimates lambda for the frozen-reference runs (least squares on
d(s_U - s_F)/dt = lambda (s_F - r) under common random numbers); builds f(s) from U; simulates the reduced model
  s' = f(s) - lambda(r)(s - r),  v' = kappa (s - v),  r <- v (or s for a student reference) every T steps
for the refreshed runs; checks P1-P6."""
import sys, re, json, math
import numpy as np
KAPPA, MEAS = 0.004, 25

def parse(path):
    runs, cal = {}, {}
    for line in open(path, errors="replace"):
        m = re.search(r"TRAJ (\S+) (s|v|r|cp) (.*)$", line)
        if m:
            runs.setdefault(m.group(1), {})[m.group(2)] = np.array([float(x) for x in m.group(3).strip().split(",")])
            continue
        m = re.search(r"DONE (\S+) a=(\S+) w=(\S+) T=(\d+) src=(\S+): .* knn=(\S+) top=(\S+) nproto=(\d+)", line)
        if m:
            d = runs.setdefault(m.group(1), {})
            d.update(a=float(m.group(2)), w=float(m.group(3)), T=int(m.group(4)), src=m.group(5).rstrip(":"),
                     knn=float(m.group(6)), top=float(m.group(7)), nproto=int(m.group(8)))
            continue
        if line.startswith("CAL "):
            try: cal = json.loads(line[4:])
            except Exception: pass
    for d in runs.values():
        if "s" in d: d["t"] = np.arange(len(d["s"])) * MEAS
    return runs, cal

def rise(d): return float(d["s"][-1] - d["s"][0])

def lam_ls(sU, d):
    """least squares through the origin on y(t) = s_U(t) - s_F(t) vs x(t) = int_0^t (s_F - r) dt."""
    t, sF, r = d["t"], d["s"], d["r"]; n = min(len(sU), len(sF)); t, sF, r, sU = t[:n], sF[:n], r[:n], sU[:n]
    e = sF - r; x = np.concatenate([[0.0], np.cumsum((e[1:] + e[:-1]) / 2 * np.diff(t))]); y = sU - sF
    sxx = float((x * x).sum())
    return float((x * y).sum() / sxx) if sxx > 0 else float("nan")

def drift_of_s(U, half=4):
    """f(s): local-quadratic derivative of s_U(t) (window 2*half+1 points), as a function of s (s made monotone)."""
    t, s = U["t"].astype(float), U["s"]; n = len(s); sl = np.zeros(n)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1); c = np.polyfit(t[lo:hi] - t[i], s[lo:hi], 2 if hi - lo >= 5 else 1)
        sl[i] = c[-2]
    sm = np.maximum.accumulate(s)   # monotone abscissa for interpolation
    def f(x): return float(np.interp(x, sm, sl))
    def ft(tt): return float(np.interp(tt, t, sl))
    return f, ft, sl

def simulate(d, f, lam_r, T, src, steps=None, ft=None, t_off=0):
    s, v, r = float(d["s"][0]), float(d["v"][0]), float(d["r"][0]) if "r" in d and math.isfinite(d["r"][0]) else float(d["v"][0])
    steps = steps or int(d["t"][-1]); out = [s]
    for k in range(steps):
        drift = ft(k + t_off) if ft else f(s)
        s_new = s + drift - lam_r(r) * (s - r); v = v + KAPPA * (s_new - v); s = s_new
        if T and (k + 1) % T == 0: r = v if src == "ema" else s
        if (k + 1) % MEAS == 0: out.append(s)
    return np.array(out)

def main(path):
    R, cal = parse(path)
    print(f"runs: {sorted(R)}")
    if cal: print(f"calibration: a*={cal.get('a'):.4g} ({cal.get('a_rule')}), w_hi={cal.get('w_hi'):.4g}, w_lo={cal.get('w_lo'):.4g} "
                  f"({cal.get('w_rule')}); lambda(w) probes {cal.get('lam_pts')}; fit {cal.get('fit')}")
    print(f"\n{'run':<12}{'a':>8}{'w':>8}{'T':>5}{'src':>5}{'s0':>8}{'v0':>8}{'r0':>8}{'s_end':>8}{'rise':>8}{'/U':>7}{'knn':>7}{'top':>6}")
    U = R.get("U"); rU = rise(U) if U else float("nan")
    for n in ["U", "F_hi", "R_T800", "R_T300", "R_T50", "R_T50_stu", "F_lo", "F_mid", "C0", "U_s1", "F_hi_s1", "R_T300_s1"]:
        if n not in R or "s" not in R[n]: print(f"{n:<12} (missing)"); continue
        d = R[n]; base = R["U_s1"] if n.endswith("_s1") and "U_s1" in R else U
        rb = rise(base) if base is not None else float("nan")
        r0 = d["r"][0] if "r" in d else float("nan")
        print(f"{n:<12}{d.get('a', float('nan')):8.4g}{d.get('w', float('nan')):8.4g}{d.get('T', 0):5d}{d.get('src', '-'):>5}"
              f"{d['s'][0]:8.4f}{d['v'][0]:8.4f}{r0:8.4f}{d['s'][-1]:8.4f}{rise(d):+8.4f}{rise(d)/rb if rb else float('nan'):7.3f}"
              f"{d.get('knn', float('nan')):7.3f}{d.get('top', float('nan')):6.2f}")
    if U is None: print("no U run: cannot score"); return
    res = {}
    # lambda estimates
    lam = {}
    for n in ("F_hi", "F_lo", "F_mid", "F_hi_s1"):
        if n not in R: continue
        base = R["U_s1"]["s"] if n.endswith("_s1") and "U_s1" in R else U["s"]
        if n == "F_mid": base = U["s"][900 // MEAS:]
        lam[n] = (lam_ls(base, R[n]), float(R[n]["r"][0]))
    print("\nlambda (LS vs U, common random numbers): " + ", ".join(f"{k}: {l:.4g} at r={r:.4f}" for k, (l, r) in lam.items()))
    if "F_hi" in lam and "F_lo" in lam and cal.get("w_hi"):
        al = math.log(lam["F_hi"][0] / lam["F_lo"][0]) / math.log(cal["w_hi"] / cal["w_lo"]) if lam["F_lo"][0] > 0 and lam["F_hi"][0] > 0 else float("nan")
        print(f"lambda ratio F_hi/F_lo = {lam['F_hi'][0]/lam['F_lo'][0]:.2f} for a 10x weight ratio (exponent {al:.2f}; calibration fit {cal.get('fit')})")
    # P1
    if "F_hi" in R:
        p1a = rise(R["F_hi"]) <= 0.25 * rU; res["P1a"] = p1a
        print(f"\nP1a rise(F_hi) <= .25 rise(U): {rise(R['F_hi']):+.4f} vs {0.25*rU:.4f} -> {'HOLDS' if p1a else 'FAILS'}")
    if "F_lo" in R and "F_hi" in R:
        fr = rise(R["F_lo"]) / rU; p1b = 0.15 <= fr <= 0.8 and rise(R["F_lo"]) - rise(R["F_hi"]) >= 0.1 * rU; res["P1b"] = p1b
        print(f"P1b F_lo fraction {fr:.3f} in [.15,.8] and exceeds F_hi by >= .1 rise(U): -> {'HOLDS' if p1b else 'FAILS'}")
    # P2 ordering
    order = [n for n in ("F_hi", "R_T800", "R_T300", "R_T50", "U") if n in R]
    vals = [rise(R[n]) for n in order]
    swaps = [(order[i], order[i + 1], vals[i] - vals[i + 1]) for i in range(len(vals) - 1) if vals[i] >= vals[i + 1]]
    p2 = len(order) == 5 and (len(swaps) == 0 or (len(swaps) == 1 and abs(swaps[0][2]) < 0.02)); res["P2"] = p2
    print(f"P2 ordering {' < '.join(f'{n}({v:+.4f})' for n, v in zip(order, vals))}; swaps {swaps} -> {'HOLDS' if p2 else 'FAILS'}")
    # P3 reduced model
    f, ft, sl = drift_of_s(U)
    pts = sorted((r, l) for k, (l, r) in lam.items() if k in ("F_hi", "F_mid") and math.isfinite(l) and l > 0)
    if pts:
        xs, ls = zip(*pts)
        lam_r = lambda r, xs=xs, ls=ls: float(np.interp(r, xs, ls)); lam_c = lambda r, l0=lam["F_hi"][0]: l0
        print(f"\nP3 reduced model: lambda(r) points {[(round(x, 4), round(l, 5)) for x, l in pts]}, kappa {KAPPA}")
        print(f"  check EMA-lag model on U: measured v_end {U['v'][-1]:.4f}; EMA of measured s gives "
              f"{float(np.interp(U['t'][-1], *_ema_of(U))):.4f}")
        ok = 0; tot = 0
        print(f"  {'run':<10}{'meas':>9}{'pred lam(r)':>12}{'ratio':>7}{'pred const':>11}{'pred f(t)':>10}")
        for n in ("R_T50", "R_T300", "R_T800", "R_T50_stu", "F_hi", "F_lo"):
            if n not in R: continue
            d = R[n]; T = d.get("T", 0); src = d.get("src", "ema")
            if n == "F_lo" and cal.get("w_hi"):
                scale = (cal["w_lo"] / cal["w_hi"]) ** (cal["fit"][0] if cal.get("fit") else 1.0)
                lr = lambda r, s_=scale: lam_r(r) * s_; lc = lambda r, s_=scale: lam_c(r) * s_
            else: lr, lc = lam_r, lam_c
            pr = simulate(d, f, lr, T, src); pc = simulate(d, f, lc, T, src); pt = simulate(d, f, lr, T, src, ft=ft)
            m_ = rise(d); p_ = pr[-1] - pr[0]; ratio = p_ / m_ if m_ else float("nan")
            good = m_ > 0 and p_ > 0 and 1 / 1.5 <= ratio <= 1.5
            tag = ""
            if n in ("R_T50", "R_T300", "R_T800"): tot += 1; ok += good; tag = "  <- P3" + (" ok" if good else " MISS")
            else: tag = "  (secondary" + (", in-sample)" if n == "F_hi" else ")")
            print(f"  {n:<10}{m_:+9.4f}{p_:+12.4f}{ratio:7.2f}{pc[-1]-pc[0]:+11.4f}{pt[-1]-pt[0]:+10.4f}{tag}")
        res["P3"] = tot == 3 and ok >= 2
        print(f"  P3: {ok}/{tot} within x1.5 -> {'HOLDS' if res['P3'] else 'FAILS'}")
    # P4
    if "R_T50_stu" in R and "R_T50" in R:
        a_, b_ = rise(R["R_T50_stu"]), rise(R["R_T50"]); p4 = a_ >= 1.5 * b_ and a_ >= 0.6 * rU; res["P4"] = p4
        print(f"\nP4 rise(R_T50_stu) {a_:+.4f} >= 1.5 x rise(R_T50) {1.5*b_:+.4f} and >= .6 rise(U) {0.6*rU:.4f} -> {'HOLDS' if p4 else 'FAILS'}")
    # P5
    if "C0" in R:
        p5 = abs(rise(R["C0"])) <= 0.25 * rU; res["P5"] = p5
        print(f"P5 |rise(C0)| {abs(rise(R['C0'])):.4f} <= .25 rise(U) {0.25*rU:.4f} -> {'HOLDS' if p5 else 'FAILS'}")
    # P6
    if all(n in R for n in ("F_hi_s1", "R_T300_s1", "U_s1")):
        a_, b_, c_ = rise(R["F_hi_s1"]), rise(R["R_T300_s1"]), rise(R["U_s1"]); p6 = a_ < b_ < c_; res["P6"] = p6
        print(f"P6 seed 1: F_hi {a_:+.4f} < R_T300 {b_:+.4f} < U {c_:+.4f} -> {'HOLDS' if p6 else 'FAILS'}")
    tops = {n: d.get("top") for n, d in R.items() if d.get("top") is not None}
    print(f"health: max teacher top over runs = {max(tops.values()) if tops else float('nan'):.2f} (< .9 required)")
    print("\nSUMMARY " + json.dumps({k: bool(v) for k, v in res.items()}))

def _ema_of(U):
    s = U["s"]; t = U["t"]; v = float(U["v"][0]); vs = [v]; tt = [0]
    for k in range(1, len(s)):   # integrate v' = kappa (s - v) with s linearly interpolated between measurements
        for j in range(MEAS):
            sj = s[k - 1] + (s[k] - s[k - 1]) * (j + 1) / MEAS; v += KAPPA * (sj - v)
        vs.append(v); tt.append(t[k])
    return np.array(tt), np.array(vs)

if __name__ == "__main__":
    main(sys.argv[1])
