"""Extra to item (ii): what happens for 1<g<2 (a<0) at beta1=0 -- the lemma restricts to g<=1,
but the table's beta1=0 row uses all gains below 2 mu = 2."""
import numpy as np
from common import specrad
rng = np.random.default_rng(7)
N = 400000
beta = rng.random(N); m = rng.random(N); r = rng.uniform(1.05, 6, N)
g = rng.uniform(1, 2, N)
a = 1 - g; eb = 1 - beta
F = (1 - beta * m) * (1 - beta * a) * (1 - m * a) - eb * g * r * (1 - beta * m * a)
plus = (1 - beta**2 * m**2 * a**2) + beta * m * (1 - beta * a) + beta * a * (1 - m * a) + m * a * (1 - beta * m) + eb * g * r * (1 - beta * m * a)
rho = specrad(beta, m, 0.0, g, r)
st = rho < 1
print('1<g<2: stable', st.sum(), ' F>0', (F > 0).sum(), ' mismatches (F>0 vs stable):', ((F > 0) != st).sum())
print('   plus-combination <=0 cases:', (plus <= 0).sum(), ' min plus:', plus.min())
print('   mismatches of (F>0 & plus>0) vs stable:', (((F > 0) & (plus > 0)) != st).sum())
# does x > x*/beta still guarantee stability for 1<g<2 ?
x = (1 - m) / eb
cond = beta * x > r - 1
bad = cond & ~st
print('   x > x*/beta yet unstable for some 1<g<2:', bad.sum(), 'of', cond.sum())
if bad.sum():
    i = np.where(bad)[0][np.argmax((beta * x - (r - 1))[bad])]
    print('   example: beta=%.4f m=%.4f g=%.4f r=%.4f  x=%.4f x*/beta=%.4f rho=%.6f' % (beta[i], m[i], g[i], r[i], x[i], (r[i] - 1) / beta[i], rho[i]))
