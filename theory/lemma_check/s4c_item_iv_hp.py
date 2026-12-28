"""High-precision re-check of item (iv) on random and extreme (beta1, omega): the maximiser over s=1/g
is found by solving dGamma/ds=0 numerically (no closed form used) and compared with the closed form."""
import mpmath as mp, random
mp.mp.dps = 60
random.seed(11)
def Gam(s, chi, mu):
    return (1 - (mu - 1) * chi * s) / ((1 - mu * chi * s) ** 2 + chi * (2 - chi) * s ** 2)
worst = [0, 0]; outside = 0; n = 0; bad_shape = 0
for t in range(1500):
    kind = t % 5
    b1 = mp.mpf(random.uniform(1e-3, 0.999)) if kind < 2 else (1 - mp.mpf(10) ** random.uniform(-6, -1) if kind == 2 else mp.mpf(10) ** random.uniform(-8, -2) if kind == 3 else mp.mpf(random.uniform(0.5, 0.99)))
    kw = random.randrange(3)
    w = mp.mpf(random.uniform(1e-3, 3.14)) if kw == 0 else (mp.mpf(10) ** random.uniform(-6, 0) if kw == 1 else mp.pi - mp.mpf(10) ** random.uniform(-6, 0))
    mu = (1 + b1) / (1 - b1); chi = 1 - mp.cos(w)
    sig = mp.sqrt(2 / (2 + (mu ** 2 - 1) * chi))
    s1 = (1 - sig) / ((mu - 1) * chi); s2 = (1 + sig) / ((mu - 1) * chi)
    Vc = (mu - 1) * (1 + sig) / (2 * (mu * sig - 1))
    # independent: golden-section style maximisation of Gamma over s in (0, s_zero) where s_zero = 1/((mu-1)chi) is the zero of Gamma
    s0 = 1 / ((mu - 1) * chi)
    f = lambda s: Gam(s, chi, mu)
    # Gamma is unimodal on (0,s0): ternary search in log-space is unsafe near 0, do it in linear space
    lo, hi = mp.mpf(0), s0
    for _ in range(400):
        a = lo + (hi - lo) / 3; b = hi - (hi - lo) / 3
        if f(a) < f(b): lo = a
        else: hi = b
    sbf = (lo + hi) / 2
    worst[0] = max(worst[0], abs(sbf - s1) / s1); worst[1] = max(worst[1], abs(f(sbf) - Vc) / Vc)
    g = 1 / s1
    if not (2 * (1 - b1) < g < 2 * mu): outside += 1
    # coarse global check that nothing beyond s0 or elsewhere exceeds Vc, and min is at s2 and negative
    pts = [s2 * mp.mpf(10) ** (mp.mpf(e) / 20) for e in range(-200, 200)]
    vals = [f(p) for p in pts]
    if max(vals) > Vc * (1 + mp.mpf(10) ** -30) or min(vals) < f(s2) * (1 + mp.mpf(10) ** -30) or f(s2) >= 0 or Vc <= 1:
        bad_shape += 1
    n += 1
print('pairs tested (60 digits):', n)
print('  max rel err: location %s, value %s' % (mp.nstr(worst[0], 3), mp.nstr(worst[1], 3)))
print('  maximiser outside (2(1-beta1), 2mu):', outside, ' ; global-shape violations:', bad_shape)
