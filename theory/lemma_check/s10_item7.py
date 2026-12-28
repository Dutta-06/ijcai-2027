"""Item 7: structure of the unstable set; gains for which no m is stable; second band; exploration over parameters."""
import numpy as np
from common import specrad
def R(beta, b1):
    return (1 + beta * b1) * (1 + beta) * (1 - b1) / (2 * (1 + b1) * (1 - beta) * (1 - beta * b1))
def grid(beta, b1, r, nm=400, ng=500):
    mu = (1 + b1) / (1 - b1)
    ms = np.concatenate([np.linspace(0, 0.995, nm), 1 - np.geomspace(1e-6, 4e-3, 20)[::-1]])
    g = np.unique(np.concatenate([np.geomspace(1e-4, 2 * mu * (1 - 1e-10), ng), np.linspace(1e-4, 2 * mu * (1 - 1e-10), ng)]))
    M, G = np.meshgrid(ms, g, indexing='ij')
    return ms, g, specrad(beta, M, b1, G, r) >= 1

for label, beta, b1, r in [('none entry', 0.996 ** 32, 0.95, 2.5), ('beta=0.80', 0.80, 0.9, 2.5), ('beta=0.85', 0.85, 0.9, 2.5), ('k=32 b1=.9', 0.996 ** 32, 0.9, 2.5)]:
    ms, g, un = grid(beta, b1, r)
    gall = un.all(0)            # gains unstable for every m
    mall = un.any(1)            # m with some unstable gain
    print('%-12s beta=%.4f b1=%.2f r=%.2f R=%.3f: gains with NO stable m: %s ; m stable for every gain: %s' % (
        label, beta, b1, r, R(beta, b1), ('%.3g..%.3g (%d grid gains)' % (g[gall].min(), g[gall].max(), gall.sum())) if gall.any() else 'none',
        ('m in %.3f..%.3f (x/x* %.3f..%.3f)' % (ms[~mall].min(), ms[~mall].max(), (1 - ms[~mall].max()) / (1 - beta) / (r - 1), (1 - ms[~mall].min()) / (1 - beta) / (r - 1))) if (~mall).any() else 'none'))
    # number of unstable runs along m for each gain (second band at large x)
    runs = (un[1:, :] & ~un[:-1, :]).sum(0) + un[0, :]
    print('             max number of separate unstable m-intervals for one gain: %d (gains with 2: %s)' % (runs.max(), ('%.3g..%.3g' % (g[runs >= 2].min(), g[runs >= 2].max())) if (runs >= 2).any() else '-'))

# exploration: whenever r < R (m=0 stable for all gains), is the unstable m-set for every gain a single interval [m_c,1)?  and when r>R ?
rng = np.random.default_rng(8)
cnt = {'r<R': [0, 0], 'r>R': [0, 0]}
ex = None
for t in range(160):
    beta = rng.uniform(0.5, 0.995); b1 = rng.choice([0.0, 0.5, 0.8, 0.9, 0.95, rng.uniform(0, 0.97)]); r = rng.uniform(1.05, 6)
    ms, g, un = grid(beta, b1, r, nm=120, ng=120)
    runs = (un[1:, :] & ~un[:-1, :]).sum(0) + un[0, :]
    key = 'r<R' if r < R(beta, b1) else 'r>R'
    cnt[key][0] += 1
    multi = (runs.max() >= 2) or un[0].any()
    cnt[key][1] += int(multi)
    if key == 'r<R' and multi and ex is None: ex = (beta, b1, r)
print('random exploration (beta in [0.5,0.995], r in [1.05,6]):')
print('   r<R (m=0 stable for every gain): %d cases, of which with m=0 unstable or >1 unstable m-interval: %d' % tuple(cnt['r<R']), ' example:', ex)
print('   r>R: %d cases, of which with m=0 unstable or >1 unstable m-interval: %d' % tuple(cnt['r>R']))
