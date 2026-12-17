# E2: dominant collapse / centring momentum on harder (overlapping) data. tau x m x beta.
import json, time, numpy as np, jax.numpy as jnp
from toy2 import *
out = []; t0 = time.time()
for sep in (0.25,):
    mus = jnp.asarray(make_mus(sep))
    for beta in (0.99, 0.0):
        for tau in (0.04, 0.06, 0.08):
            for m in (0.9, 0.99, 0.999, 1.0):
                for s in range(3):
                    pt, c, tr = train(tau, tau, 0.0, m, beta, 1e-3, 0.0, 0.4, 0.8, s, mus, 6000)
                    r = evaluate(pt, c, tau, np.asarray(mus)); r.update(sep=sep, beta=beta, tau=tau, m=m, seed=s,
                        cmax=[float(v) for v in np.asarray(tr[2])[::200]])
                    out.append(r)
json.dump(out, open("e2.json", "w"))
print(f"E2 {time.time()-t0:.0f}s  sep=0.25 sig_a=0.4 steps=6000. cell = state, median H_mean, median NMI")
for beta in (0.99, 0.0):
    print(f" teacher EMA beta={beta}\n  tau\\m " + " ".join(f"{m:>15}" for m in (0.9, 0.99, 0.999, 1.0)))
    for tau in (0.04, 0.06, 0.08):
        cells = []
        for m in (0.9, 0.99, 0.999, 1.0):
            rr = [q for q in out if q["beta"] == beta and q["tau"] == tau and q["m"] == m]
            cells.append("".join(label(q) for q in rr) + f" {np.median([q['Hmean'] for q in rr]):.2f} {np.median([q['nmi'] for q in rr]):.2f}")
        print(f"  {tau:<5} " + " ".join(f"{x:>15}" for x in cells))
