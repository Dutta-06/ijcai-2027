# E4: hysteresis. Constant tau_t vs warm-up 0.04 -> tau_t over 2000 steps, then hold 4000 steps.
import json, time, numpy as np, jax.numpy as jnp
from toy2 import *
mus = jnp.asarray(make_mus(0.6)); out = []; t0 = time.time()
print("E4: sep=0.6, m=0.9, beta=0.99, sig_a=0.4, 6000 steps. cell = labels over 2 seeds + median H_ind")
for tau in (0.09, 0.10, 0.11, 0.12, 0.15, 0.2, 0.3):
    row = []
    for mode, (t0_, w) in (("const", (tau, 0.0)), ("warm", (0.04, 2000.0))):
        rr = []
        for s in range(2):
            pt, c, tr = train(t0_, tau, w, 0.9, 0.99, 1e-3, 0.0, 0.4, 0.8, s, mus, 6000)
            r = evaluate(pt, c, tau, np.asarray(mus)); r.update(tau=tau, mode=mode, seed=s); out.append(r); rr.append(r)
        row.append(f"{mode}: {''.join(label(q) for q in rr)} H_ind={np.median([q['Hind'] for q in rr]):.2f} nmi={np.median([q['nmi'] for q in rr]):.2f}")
    print(f" tau_t={tau:<5} " + "   ".join(row), flush=True)
json.dump(out, open("e4.json", "w"))
