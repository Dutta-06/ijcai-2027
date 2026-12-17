"""Configurable DINO toy: data separation, augmentation strength, tau_t warm-up schedule, teacher EMA beta.
Same model and metrics as toy.py."""
import jax, jax.numpy as jnp, numpy as np, json, sys, time
from functools import partial
import toy
from toy import init, logits, enc, D, C, K, B, TAU_S

WSD = 0.25   # within-cluster std

def make_mus(sep, seed=0):
    return np.random.default_rng(seed).normal(size=(C, D)) * sep

@partial(jax.jit, static_argnames=("steps",))
def train(tau0, tau1, warm, m, beta, lr, wd, sig_a, keep, seed, mus, steps):
    key = jax.random.PRNGKey(seed); key, k0 = jax.random.split(key)
    ps = init(k0); pt = ps
    mo = jax.tree.map(jnp.zeros_like, ps); ve = jax.tree.map(jnp.zeros_like, ps); c = jnp.zeros(K)
    def aug(k, x):
        k1, k2 = jax.random.split(k)
        return (x + sig_a * jax.random.normal(k1, x.shape)) * jax.random.bernoulli(k2, keep, x.shape) / keep
    def loss_fn(ps, pt, c, x1, x2, tau_t):
        lt1, lt2 = logits(pt, x1), logits(pt, x2)
        q1 = jax.lax.stop_gradient(jax.nn.softmax((lt1 - c) / tau_t)); q2 = jax.lax.stop_gradient(jax.nn.softmax((lt2 - c) / tau_t))
        s1 = jax.nn.log_softmax(logits(ps, x1) / TAU_S); s2 = jax.nn.log_softmax(logits(ps, x2) / TAU_S)
        return -0.5 * (jnp.sum(q1 * s2, 1).mean() + jnp.sum(q2 * s1, 1).mean()), jax.lax.stop_gradient(jnp.concatenate([lt1, lt2]).mean(0))
    def step(carry, k):
        ps, pt, mo, ve, c, key = carry
        key, ka, kb, kx, kn = jax.random.split(key, 5)
        tau_t = tau1 + (tau0 - tau1) * jnp.clip(1 - k / jnp.maximum(warm, 1.0), 0, 1)
        lab = jax.random.randint(ka, (B,), 0, C)
        x = mus[lab] + WSD * jax.random.normal(kx, (B, D))
        (L, bm), g = jax.value_and_grad(loss_fn, has_aux=True)(ps, pt, c, aug(kb, x), aug(kn, x), tau_t)
        t = k + 1.0
        mo = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, mo, g)
        ve = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, ve, g)
        ps = jax.tree.map(lambda p, a, b: p - lr * ((a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8) + wd * p), ps, mo, ve)
        pt = jax.tree.map(lambda a, b: beta * a + (1 - beta) * b, pt, ps)
        c = m * c + (1 - m) * bm
        return (ps, pt, mo, ve, c, key), (L, jnp.linalg.norm(bm - c), jnp.max(c) - jnp.min(c))
    (ps, pt, mo, ve, c, key), tr = jax.lax.scan(step, (ps, pt, mo, ve, c, key), jnp.arange(steps, dtype=jnp.float32))
    return pt, c, tr

def evaluate(pt, c, tau_t, mus, seed=123):
    r = np.random.default_rng(seed)
    lab = r.integers(C, size=4000); x = mus[lab] + WSD * r.normal(size=(4000, D))
    lt = np.asarray(logits(pt, jnp.asarray(x)))
    q = np.asarray(jax.nn.softmax((lt - np.asarray(c)) / tau_t))
    Hind = float(np.mean(-np.sum(q * np.log(q + 1e-12), 1)) / np.log(K))
    qm = q.mean(0); Hmean = float(-np.sum(qm * np.log(qm + 1e-12)) / np.log(K))
    a = q.argmax(1)
    def ent(v):
        _, n = np.unique(v, return_counts=True); p = n / n.sum(); return -np.sum(p * np.log(p))
    Hl, Ha, Hj = ent(lab), ent(a), ent(lab * 1000 + a)
    nmi = float((Hl + Ha - Hj) / max(np.sqrt(Hl * Ha), 1e-12)) if Ha > 0 else 0.0
    return dict(Hind=Hind, Hmean=Hmean, nmi=nmi, nproto=int(len(np.unique(a))), top_share=float(np.bincount(a, minlength=K).max() / len(a)))

def rho_max(mus, sig_a, keep, n=40000, seed=7):
    """Largest cross-view / single-view variance ratio over linear readouts of the input:
    lambda_max(S_self^{-1} S_cross). Predicted uniform-collapse threshold: tau_t* = rho_max * tau_s."""
    r = np.random.default_rng(seed)
    lab = r.integers(C, size=n); x = mus[lab] + WSD * r.normal(size=(n, D))
    a1 = (x + sig_a * r.normal(size=x.shape)) * (r.random(x.shape) < keep) / keep
    a2 = (x + sig_a * r.normal(size=x.shape)) * (r.random(x.shape) < keep) / keep
    a1 -= a1.mean(0); a2 -= a2.mean(0)
    Ss = (a1.T @ a1 + a2.T @ a2) / (2 * n); Sc = (a1.T @ a2 + a2.T @ a1) / (2 * n)
    L = np.linalg.cholesky(Ss); Li = np.linalg.inv(L)
    return float(np.linalg.eigvalsh(Li @ Sc @ Li.T).max())

def label(r):
    return "U" if r["Hind"] > 0.8 else ("D" if r["Hmean"] < 0.12 else ".")
