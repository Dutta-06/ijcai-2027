"""Fit the momentum student model to centre-kick traces (registered as B39 S2 and B40m M4).
  du_{t+1} = du_t - kappa mom_t,  mom_t = b1 mom_{t-1} + (1-b1)(du_t - a r d(v-c)_t)
Free-running simulation from the kick with the recorded v_t - c_t as input; least squares on u.
Usage: python3 kick_mom_fit.py b39 KAGGLE_LOG   |   python3 kick_mom_fit.py mini RESULTS.jsonl   |   python3 kick_mom_fit.py selftest"""
import sys, re, json, numpy as np
R = 0.1 / 0.04
KAPPAS = np.exp(np.linspace(np.log(0.002), np.log(2.0), 140))
B1S = np.round(np.concatenate([np.arange(0, 0.8, 0.1), np.arange(0.8, 0.991, 0.01)]), 3)

def simulate(i, kappa, b1, i_pre):
    n = len(i); u = np.empty(n); u[0] = i_pre; mom = 0.0
    for t in range(n - 1):
        mom = b1 * mom + (1 - b1) * (u[t] - i[t])
        u[t + 1] = u[t] - kappa * mom
        if abs(u[t + 1]) > 1e6: u[t + 1:] = np.nan; break
    return u

def fit(u_obs, i, i_pre, b1s, kappas=KAPPAS):
    best = None; tss = float(((u_obs - u_obs.mean()) ** 2).sum())
    for b1 in b1s:
        for k in kappas:
            us = simulate(i, k, b1, i_pre)
            if not np.all(np.isfinite(us)): continue
            A = np.stack([us, np.ones_like(us)], 1); coef = np.linalg.lstsq(A, u_obs, rcond=None)[0]
            rss = float(((A @ coef - u_obs) ** 2).sum())
            if best is None or rss < best["rss"]: best = dict(rss=rss, kappa=float(k), b1=float(b1), a=float(coef[0]), r2=1 - rss / tss)
    return best

def report(name, u, v, c_used, i_pre, extra=""):
    i = R * (np.asarray(v) - np.asarray(c_used)); u = np.asarray(u)
    f9 = fit(u, i, i_pre, [0.9]); f0 = fit(u, i, i_pre, [0.0]); ff = fit(u, i, i_pre, B1S)
    A = np.stack([i, np.ones_like(i)], 1); co = np.linalg.lstsq(A, u, rcond=None)[0]; r2i = 1 - float(((A @ co - u) ** 2).sum()) / float(((u - u.mean()) ** 2).sum())
    print(f"{name:38s} b1=.9: kappa {f9['kappa']:.4f} a {f9['a']:+.2f} R2 {f9['r2']:.3f} | b1=0: kappa {f0['kappa']:.4f} a {f0['a']:+.2f} R2 {f0['r2']:.3f} "
          f"| RSS(.9)/RSS(0) {f9['rss'] / f0['rss']:.2f} | free: b1 {ff['b1']:.2f} kappa {ff['kappa']:.4f} a {ff['a']:+.2f} R2 {ff['r2']:.3f} | instant R2 {r2i:.3f} {extra}")
    return f9, f0, ff

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selftest":
        rng = np.random.default_rng(0)
        for kap, b1, beta, m, noise in [(0.27, 0.9, 0.99, 0.975, 0.002), (0.026, 0.9, 0.99, 0.975, 0.002), (0.3, 0.0, 0.88, 0.46, 0.002), (0.3, 0.95, 0.88, 0.46, 0.002), (0.026, 0.9, 0.996, 0.99, 0.006)]:
            n = 300; u = np.zeros(n); v = np.zeros(n); c = np.zeros(n); mom = 0.0; c[0] = 0.016
            for t in range(n - 1):
                mom = b1 * mom + (1 - b1) * (u[t] - R * (v[t] - c[t])); u[t + 1] = u[t] - kap * mom
                v[t + 1] = beta * v[t] + (1 - beta) * u[t + 1]; c[t + 1] = m * c[t] + (1 - m) * v[t]
            report(f"true kappa {kap} b1 {b1} beta {beta}", u + noise * rng.standard_normal(n), v + 0.3 * noise * rng.standard_normal(n), c, 0.0)
    elif mode in ("b39", "b41"):
        PRE = 200 if mode == "b39" else 60
        for l in open(sys.argv[2]):
            if " KICKRAW " not in l: continue
            name = re.search(r"KICKRAW (\S+)", l).group(1); d = json.loads(l[l.index("{"):])
            u, v, c = map(np.array, (d["u"], d["v"], d["c"])); pre = PRE; delta = 0.4 * 0.04
            cu = np.concatenate([[c[0]], c[:-1]]); cu[pre] += delta      # c is logged after each step's update; the kick is added before step `pre`
            n = min(len(u), len(v), len(cu)); u, v, cu = u[:n], v[:n], cu[:n]
            lo = 20 if pre > 40 else 5
            i_pre = float(R * (v[lo:pre] - cu[lo:pre]).mean())
            sd = float(u[lo:pre].std())
            report(name, u[pre:], v[pre:], cu[pre:], i_pre, extra=f"| pre-kick sd(u) {sd:.5f}, expected DC step {-R * delta:+.4f}, u shift {u[pre + 100:pre + 200].mean() - u[lo:pre].mean():+.4f}")
    elif mode == "mini":
        for l in open(sys.argv[2]):
            rec = json.loads(l); cfg = rec["cfg"]
            for k in rec.get("kicks", []):
                u, v, c = map(np.array, (k["u"], k["v"], k["c"]))
                i_pre = float(R * (v[0] - (c[0] - k["delta"])))
                report(f"mini b1={cfg['b1']} x/x*={cfg['ratio']} kick@{k['step']}", u, v, c, i_pre, extra=f"| lr {k['lr'][0]:.1e}")
