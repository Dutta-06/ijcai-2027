"""DINO go/no-go toy (JAX, CPU).
Data: C Gaussian clusters in R^D; augmentation = additive noise + random feature dropout; two views per sample.
Student: MLP encoder D-128-64 (GELU) -> head 64-32 -> l2-normalise -> weight-normalised prototypes (K) -> logits in [-1,1].
Teacher: EMA of student (rate beta). Teacher probs = softmax((l_t - c)/tau_t); student = softmax(l_s/tau_s).
Centre: c <- m c + (1-m) mean_batch(l_t).   m = 1 with c0 = 0 means 'no centring'.
Loss: symmetric cross-view cross-entropy. Adam, optional decoupled weight decay.
Metrics (clean eval set, teacher): H_ind = mean per-sample entropy / log K (-> 1 means uniform collapse),
H_mean = entropy of batch-averaged probs / log K (-> 0 means dominant collapse), NMI(argmax, cluster),
kNN accuracy of encoder features.
"""
import jax, jax.numpy as jnp, numpy as np, json, sys, itertools, time
from functools import partial

D, C, K, H, E, Z = 32, 10, 64, 128, 64, 32
B, TAU_S = 256, 0.1

def make_data(seed):
    r = np.random.default_rng(seed)
    mus = r.normal(size=(C, D)) * 0.6
    return mus

def init(key):
    ks = jax.random.split(key, 5)
    g = lambda k, a, b: jax.random.normal(k, (a, b)) * jnp.sqrt(2.0 / a)
    return dict(W1=g(ks[0], D, H), b1=jnp.zeros(H), W2=g(ks[1], H, E), b2=jnp.zeros(E),
                W3=g(ks[2], E, Z), b3=jnp.zeros(Z), P=jax.random.normal(ks[3], (Z, K)))

def enc(p, x):
    h = jax.nn.gelu(x @ p["W1"] + p["b1"])
    return jax.nn.gelu(h @ p["W2"] + p["b2"])

def logits(p, x):
    e = enc(p, x)
    z = e @ p["W3"] + p["b3"]
    z = z / (jnp.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    Pn = p["P"] / jnp.linalg.norm(p["P"], axis=0, keepdims=True)
    return z @ Pn

def augment(key, x):
    k1, k2 = jax.random.split(key)
    return (x + 0.4 * jax.random.normal(k1, x.shape)) * jax.random.bernoulli(k2, 0.8, x.shape) / 0.8

def loss_fn(ps, pt, c, x1, x2, tau_t):
    lt1, lt2 = logits(pt, x1), logits(pt, x2)
    qt1 = jax.nn.softmax((lt1 - c) / tau_t); qt2 = jax.nn.softmax((lt2 - c) / tau_t)
    ls1 = jax.nn.log_softmax(logits(ps, x1) / TAU_S); ls2 = jax.nn.log_softmax(logits(ps, x2) / TAU_S)
    qt1, qt2 = jax.lax.stop_gradient(qt1), jax.lax.stop_gradient(qt2)
    L = -0.5 * (jnp.sum(qt1 * ls2, 1).mean() + jnp.sum(qt2 * ls1, 1).mean())
    return L, jax.lax.stop_gradient(jnp.concatenate([lt1, lt2]).mean(0))

@partial(jax.jit, static_argnames=("steps",))
def train(tau_t, m, beta, lr, wd, seed, mus, steps):
    key = jax.random.PRNGKey(seed)
    key, k0 = jax.random.split(key)
    ps = init(k0); pt = ps
    mo = jax.tree.map(jnp.zeros_like, ps); ve = jax.tree.map(jnp.zeros_like, ps)
    c = jnp.zeros(K)
    def step(carry, k):
        ps, pt, mo, ve, c, key = carry
        key, ka, kb, kx, kn = jax.random.split(key, 5)
        lab = jax.random.randint(ka, (B,), 0, C)
        x = mus[lab] + 0.25 * jax.random.normal(kx, (B, D))
        x1, x2 = augment(kb, x), augment(kn, x)
        (L, bm), g = jax.value_and_grad(loss_fn, has_aux=True)(ps, pt, c, x1, x2, tau_t)
        t = k + 1.0
        mo = jax.tree.map(lambda a, b: 0.9 * a + 0.1 * b, mo, g)
        ve = jax.tree.map(lambda a, b: 0.999 * a + 0.001 * b * b, ve, g)
        ps = jax.tree.map(lambda p, a, b: p - lr * ((a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8) + wd * p),
                          ps, mo, ve)
        pt = jax.tree.map(lambda a, b: beta * a + (1 - beta) * b, pt, ps)
        c = m * c + (1 - m) * bm
        return (ps, pt, mo, ve, c, key), (L, jnp.linalg.norm(bm - c))
    (ps, pt, mo, ve, c, key), (Ls, cm) = jax.lax.scan(step, (ps, pt, mo, ve, c, key), jnp.arange(steps, dtype=jnp.float32))
    return pt, c, Ls, cm

def evaluate(pt, c, tau_t, mus, seed=123):
    r = np.random.default_rng(seed)
    lab = r.integers(C, size=4000); x = mus[lab] + 0.25 * r.normal(size=(4000, D))
    lt = np.asarray(logits(pt, jnp.asarray(x)))
    q = np.asarray(jax.nn.softmax((lt - np.asarray(c)) / tau_t))
    Hind = float(np.mean(-np.sum(q * np.log(q + 1e-12), 1)) / np.log(K))
    qm = q.mean(0); Hmean = float(-np.sum(qm * np.log(qm + 1e-12)) / np.log(K))
    a = q.argmax(1)
    # NMI
    from math import log
    def ent(v):
        _, n = np.unique(v, return_counts=True); p = n / n.sum(); return -np.sum(p * np.log(p))
    joint = lab * 1000 + a
    Hl, Ha, Hj = ent(lab), ent(a), ent(joint)
    nmi = float((Hl + Ha - Hj) / max(np.sqrt(Hl * Ha), 1e-12)) if Ha > 0 else 0.0
    f = np.asarray(enc(pt, jnp.asarray(x))); f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    tr, te = slice(0, 2000), slice(2000, 4000)
    nn = np.argmax(f[te] @ f[tr].T, 1); knn = float(np.mean(lab[tr][nn] == lab[te]))
    return dict(Hind=Hind, Hmean=Hmean, nmi=nmi, knn=knn, nproto=int(len(np.unique(a))))

if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    mus = jnp.asarray(make_data(0))
    t0 = time.time()
    pt, c, Ls, cm = train(0.04, 0.9, 0.99, 1e-3, 0.0, 0, mus, steps)
    print("compile+run", time.time() - t0)
    print(evaluate(pt, c, 0.04, np.asarray(mus)), float(Ls[-1]))
    t0 = time.time()
    pt, c, Ls, cm = train(0.04, 0.9, 0.99, 1e-3, 0.0, 1, mus, steps)
    print("run", time.time() - t0)
