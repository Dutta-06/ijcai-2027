# E8: state-dependent loop gain gamma = lambda_max(J_s^{-1} J_t) on 1-perp at the trained state (E5 setting).
# Theorem B' (slow-teacher limit): critical 1-m* = (1-beta)(gamma - 1). Compare with E5 onset brackets.
import numpy as np, jax, jax.numpy as jnp
from toy2 import *
mus = make_mus(0.25); jm = jnp.asarray(mus)
obs = {(0.999, 0.04): "0.002-0.004", (0.999, 0.06): "0.0005-0.001", (0.998, 0.04): "0.004-0.008", (0.998, 0.06): "0.001-0.002"}
def gain(pt, c, tau_t, n=8000, seed=5):
    r = np.random.default_rng(seed)
    lab = r.integers(C, size=n); x = mus[lab] + WSD * r.normal(size=(n, D))
    a = lambda: (x + 0.4 * r.normal(size=x.shape)) * (r.random(x.shape) < 0.8) / 0.8
    l1, l2 = np.asarray(logits(pt, jnp.asarray(a()))), np.asarray(logits(pt, jnp.asarray(a())))
    q = np.asarray(jax.nn.softmax((l1 - np.asarray(c)) / tau_t)); p = np.asarray(jax.nn.softmax(l2 / TAU_S))
    Jt = (np.diag(q.mean(0)) - q.T @ q / n) / tau_t; Js = (np.diag(p.mean(0)) - p.T @ p / n) / TAU_S
    # restrict to 1-perp and to the support where Js is non-degenerate
    P = np.eye(K) - 1.0 / K; Js, Jt = P @ Js @ P, P @ Jt @ P
    w, V = np.linalg.eigh(Js); keep = w > 1e-6 * w.max()
    Vi = V[:, keep] / np.sqrt(w[keep])
    return float(np.linalg.eigvalsh(Vi.T @ Jt @ Vi).max()), int(keep.sum())
for beta in (0.999, 0.998):
    for tau in (0.04, 0.06):
        gs = []
        for s in range(2):
            pt, c, tr = train(tau, tau, 0.0, 0.992, beta, 1e-3, 0.0, 0.4, 0.8, s, jm, 20000)
            gs.append(gain(pt, c, tau))
        g = np.median([v[0] for v in gs])
        print(f"beta={beta} tau_t={tau}: r={TAU_S/tau:.2f} gamma={g:.2f} (dims {gs[0][1]}) "
              f"-> predicted 1-m* r-based {(1-beta)*(TAU_S/tau-1):.5f}, gamma-based {(1-beta)*(g-1):.5f} | E5 onset {obs[(beta,tau)]}", flush=True)
