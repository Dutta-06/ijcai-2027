# E3: uniform-collapse threshold vs augmentation strength; compare with tau* = rho_max * tau_s.
import json, time, numpy as np, jax.numpy as jnp
from toy2 import *
mus = jnp.asarray(make_mus(0.6)); out = []; t0 = time.time()
TAUS = [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11]
print("E3: sep=0.6, m=0.9, beta=0.99, 3000 steps; row = augmentation noise; '.'=healthy U=uniform-collapsed (2 seeds each)")
for sig in (0.4, 0.8, 1.2, 1.6, 2.4):
    rho = rho_max(np.asarray(mus), sig, 0.8)
    row = []
    for tau in TAUS:
        lab = ""
        for s in range(2):
            pt, c, tr = train(tau, tau, 0.0, 0.9, 0.99, 1e-3, 0.0, sig, 0.8, s, mus, 3000)
            r = evaluate(pt, c, tau, np.asarray(mus)); r.update(sig=sig, tau=tau, seed=s, rho=rho); out.append(r); lab += label(r)
        row.append(lab)
    print(f" sig_a={sig:<4} rho_max={rho:.3f} predicted tau*={rho*TAU_S:.3f} | " + " ".join(f"{t}:{l}" for t, l in zip(TAUS, row)), flush=True)
json.dump(out, open("e3.json", "w"))
print(f"{time.time()-t0:.0f}s")
