"""Item (ii) near the boundary F=0, in 40-digit arithmetic: eigenvalues of the 4x4 map (beta1=0) just on either side."""
import mpmath as mp, random
mp.mp.dps = 40
random.seed(99)
def rho(beta, m, g, r):
    hrow = [0, 1, -r, r]
    urow = [-g * v for v in hrow]; urow[1] += 1
    vrow = [(1 - beta) * v for v in urow]; vrow[2] += beta
    crow = [0, 0, 1 - m, m]
    return max(abs(e) for e in mp.eig(mp.matrix([hrow, urow, vrow, crow]), left=False, right=False))
def F(beta, m, g, r):
    a = 1 - g
    return (1 - beta * m) * (1 - beta * a) * (1 - m * a) - (1 - beta) * g * r * (1 - beta * m * a)
n = 0; bad = 0; skipped = 0
for t in range(1500):
    kind = t % 4
    beta = mp.mpf(random.uniform(0.01, 0.999)) if kind != 1 else 1 - mp.mpf(10) ** random.uniform(-6, -1)
    g = mp.mpf(random.uniform(0.001, 1.0)) if kind != 2 else mp.mpf(10) ** random.uniform(-6, -1)
    if kind == 3: g = 1 - mp.mpf(10) ** random.uniform(-8, -1)
    if t % 50 == 0: g = mp.mpf(1)
    r = mp.mpf(random.choice([1.05, 6.0, random.uniform(1.05, 6)]))
    # roots of F in m (quadratic, or linear when a*beta = 0)
    a = 1 - g
    c2 = beta * a * (1 - beta * a)
    f0 = F(beta, mp.mpf(0), g, r); f1 = F(beta, mp.mpf(1), g, r); fh = F(beta, mp.mpf('0.5'), g, r)
    # interpolate quadratic through three points
    A2 = 2 * (f1 - 2 * fh + f0); B2 = f1 - f0 - A2; C2 = f0
    if abs(A2) > mp.mpf(10) ** -30 * abs(B2):
        disc = B2 * B2 - 4 * A2 * C2
        if disc < 0: skipped += 1; continue
        q = -(B2 + mp.sign(B2) * mp.sqrt(disc)) / 2
        roots = [q / A2, C2 / q]
    else:
        roots = [-C2 / B2]
    roots = [x for x in roots if 0 < x < 1]
    if not roots: skipped += 1; continue
    for m0 in roots:
        for d in (mp.mpf(10) ** -7, -mp.mpf(10) ** -7, mp.mpf(10) ** -3, -mp.mpf(10) ** -3):
            m = m0 + d * min(m0, 1 - m0)
            Fv = F(beta, m, g, r); st = rho(beta, m, g, r) < 1
            n += 1
            if (Fv > 0) != st:
                bad += 1; print('MISMATCH beta=%s m=%s g=%s r=%s F=%s' % (mp.nstr(beta, 12), mp.nstr(m, 12), mp.nstr(g, 12), mp.nstr(r, 6), mp.nstr(Fv, 5)))
print('near-boundary tests: %d  mismatches: %d  (parameter sets without a root of F in (0,1): %d)' % (n, bad, skipped))
