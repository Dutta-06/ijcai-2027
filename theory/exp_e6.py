# E6: rho in feature space. rho_max over linear readouts of (a) input, (b) encoder features at init,
# (c) encoder features of a trained healthy network (warm-up run). Prediction: const-tau threshold ~ rho_init * tau_s,
# warm-up ceiling ~ rho_trained * tau_s (<= tau_s).
import json, numpy as np, jax, jax.numpy as jnp
from toy2 import *
from toy import enc, init
def rho_feat(featfn, mus, sig, keep, n=30000, seed=7):
    r = np.random.default_rng(seed)
    lab = r.integers(C, size=n); x = mus[lab] + WSD * r.normal(size=(n, D))
    a1 = (x + sig * r.normal(size=x.shape)) * (r.random(x.shape) < keep) / keep
    a2 = (x + sig * r.normal(size=x.shape)) * (r.random(x.shape) < keep) / keep
    f1, f2 = np.array(featfn(jnp.asarray(a1))), np.array(featfn(jnp.asarray(a2)))
    f1 -= f1.mean(0); f2 -= f2.mean(0)
    Ss = (f1.T @ f1 + f2.T @ f2) / (2 * n) + 1e-6 * np.eye(f1.shape[1]); Sc = (f1.T @ f2 + f2.T @ f1) / (2 * n)
    Li = np.linalg.inv(np.linalg.cholesky(Ss))
    return float(np.linalg.eigvalsh(Li @ Sc @ Li.T).max())
if __name__ == "__main__":
    mus = make_mus(0.6); jm = jnp.asarray(mus)
    print("sig_a | rho_input | rho_enc_init (3 seeds) | rho_enc_trained (warm-up to 0.09, 2 seeds) | observed const boundary (E3)")
    obs = {0.4: "0.09-0.10", 0.8: "0.08-0.09", 1.2: "0.05-0.06", 1.6: "~0.04", 2.4: "<0.03"}
    for sig in (0.4, 0.8, 1.2, 1.6, 2.4):
        ri = rho_max(mus, sig, 0.8)
        r0 = [rho_feat(lambda x, p=init(jax.random.split(jax.random.PRNGKey(s))[1]): enc(p, x), mus, sig, 0.8) for s in range(3)]
        rt = []
        for s in range(2):
            pt, c, tr = train(0.04, 0.09 if sig < 1 else 0.04, 2000.0, 0.9, 0.99, 1e-3, 0.0, sig, 0.8, s, jm, 6000)
            rt.append(rho_feat(lambda x: enc(pt, x), mus, sig, 0.8))
        print(f" {sig:<4} | {ri:.3f} | " + " ".join(f"{v:.3f}" for v in r0) + " | " + " ".join(f"{v:.3f}" for v in rt) + f" | {obs[sig]}", flush=True)
