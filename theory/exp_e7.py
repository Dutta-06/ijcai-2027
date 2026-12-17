# E7: warm-up ceiling. Prediction (Cor. A3): warm-up from below threshold to tau_final survives iff
# tau_final < rho_trained * tau_s, where rho_trained (E6) = 0.896 (sig 0.8), 0.729 (1.2), 0.549 (1.6);
# constant schedules survive only below ~rho_input * tau_s (E3).
import json, sys, numpy as np, jax.numpy as jnp
from toy2 import *
from exp_e6 import rho_feat
sig = float(sys.argv[1]); start = float(sys.argv[2]); finals = [float(v) for v in sys.argv[3].split(",")]
mus = make_mus(0.6); jm = jnp.asarray(mus); out = []
pred = {0.8: 0.0896, 1.2: 0.0729, 1.6: 0.0549}[sig]
print(f"E7 sig_a={sig}: predicted warm-up ceiling rho_trained*tau_s = {pred:.4f}; const boundary from E3", flush=True)
for tf in finals:
    row = []
    for mode, (t0, w) in (("const", (tf, 0.0)), ("warm", (start, 2000.0))):
        rr = []
        for s in range(2):
            pt, c, tr = train(t0, tf, w, 0.9, 0.99, 1e-3, 0.0, sig, 0.8, s, jm, 6000)
            r = evaluate(pt, c, tf, mus); r.update(sig=sig, tf=tf, mode=mode, seed=s)
            r["rho_end"] = rho_feat(lambda x: enc(pt, x), mus, sig, 0.8, n=15000); out.append(r); rr.append(r)
        row.append(f"{mode}:{''.join(label(q) for q in rr)} Hind={np.median([q['Hind'] for q in rr]):.2f} rho_end={np.median([q['rho_end'] for q in rr]):.2f}")
    print(f" tau_final={tf:<5} " + "   ".join(row), flush=True)
json.dump(out, open(f"e7_{sig}.json", "w"))
