# E5: parameter-free centring law  1-m > (1-beta)(tau_s/tau_t - 1)  (slow-teacher limit; exact boundary is
# slightly more lenient when the student is not infinitely fast). Overlapping data so dominant collapse is possible.
import json, time, sys, numpy as np, jax.numpy as jnp
from toy2 import *
mus = jnp.asarray(make_mus(0.25)); out = []; t0 = time.time()
beta = float(sys.argv[1])
print(f"E5 beta={beta}: sep=0.25 sig_a=0.4 20000 steps; cell = labels over 2 seeds + median H_mean", flush=True)
for tau in (0.04, 0.06):
    pred = (1 - beta) * (TAU_S / tau - 1)
    row = []
    for om in (0.0005, 0.001, 0.002, 0.004, 0.008):
        rr = []
        for s in range(2):
            pt, c, tr = train(tau, tau, 0.0, 1 - om, beta, 1e-3, 0.0, 0.4, 0.8, s, mus, 20000)
            r = evaluate(pt, c, tau, np.asarray(mus)); r.update(beta=beta, tau=tau, om=om, seed=s, pred=pred); out.append(r); rr.append(r)
        row.append(f"1-m={om}:{''.join(label(q) for q in rr)}({np.median([q['Hmean'] for q in rr]):.2f})")
    print(f" tau_t={tau} predicted 1-m* = {pred:.5f} | " + "  ".join(row), flush=True)
json.dump(out, open(f"e5_{beta}.json", "w")); print(f"{time.time()-t0:.0f}s")
