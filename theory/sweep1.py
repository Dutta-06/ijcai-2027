import json, sys, time, numpy as np, jax.numpy as jnp
from toy import *
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
beta, lr, wd = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
tag = sys.argv[5]
TAUS = [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.15, 0.2]
MS = [0.0, 0.5, 0.9, 0.99, 0.999, 1.0]
mus = jnp.asarray(make_data(0)); out = []
t0 = time.time()
for tau in TAUS:
    for m in MS:
        for s in range(3):
            pt, c, Ls, cm = train(tau, m, beta, lr, wd, s, mus, steps)
            r = evaluate(pt, c, tau, np.asarray(mus)); cmn = np.asarray(cm)
            r.update(tau=tau, m=m, seed=s, finite=bool(np.all(np.isfinite(np.asarray(Ls)))),
                     cm_traj=[float(v) for v in cmn[:: steps // 30]])
            out.append(r)
json.dump(out, open(f"sweep_{tag}.json", "w"))
print(f"{time.time()-t0:.0f}s  beta={beta} lr={lr} wd={wd} steps={steps}")
def cell(rr):
    hi = np.median([q["Hind"] for q in rr]); hm = np.median([q["Hmean"] for q in rr]); nmi = np.median([q["nmi"] for q in rr])
    lab = "U" if hi > 0.8 else ("D" if hm < 0.12 else ".")
    return f"{lab}{nmi:4.2f}"
print("cell = state + median NMI;  U = uniform collapse (H_ind>0.8), D = dominant collapse (H_mean<0.12), . = healthy")
print("tau_t\\m " + " ".join(f"{m:>6}" for m in MS))
for tau in TAUS:
    print(f"{tau:<7} " + " ".join(f"{cell([q for q in out if q['tau']==tau and q['m']==m]):>6}" for m in MS))
