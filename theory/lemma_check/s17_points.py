"""Single-point counterexamples quoted in the report, eigenvalues of the 4x4 map in double and 40-digit arithmetic,
and independently by iterating the four update equations."""
import numpy as np, mpmath as mp
from common import eigs
mp.mp.dps = 40
def rho_mp(beta, m, beta1, g, r):
    beta, m, beta1, g, r = [mp.mpf(str(v)) for v in (beta, m, beta1, g, r)]
    hrow = [beta1, 1 - beta1, -(1 - beta1) * r, (1 - beta1) * r]
    urow = [-g * v for v in hrow]; urow[1] += 1
    vrow = [(1 - beta) * v for v in urow]; vrow[2] += beta
    crow = [0, 0, 1 - m, m]
    E = mp.eig(mp.matrix([hrow, urow, vrow, crow]), left=False, right=False)
    return max(E, key=abs)
def simulate(beta, m, beta1, g, r, n=3000):
    h, u, v, c = 0.0, 1.0, 0.3, -0.2
    amps = []
    for t in range(n):
        h = beta1 * h + (1 - beta1) * (u - r * (v - c))
        u = u - g * h
        v_old = v
        v = beta * v + (1 - beta) * u
        c = m * c + (1 - m) * v_old
        amps.append(abs(u) + abs(v) + abs(c) + abs(h))
    amps = np.array(amps)
    # growth rate per step from the envelope over the last third vs the middle third
    a1 = np.log(amps[n // 3: 2 * n // 3].max()); a2 = np.log(amps[2 * n // 3:].max())
    return np.exp((a2 - a1) / (n / 3))
pts = [('m=0 claim, r=4', 0.88, 0.0, 0.9, 37.0, 4.0), ('m=0 claim, r=4', 0.88, 0.0, 0.9, 5.0, 4.0),
       ('2nd band', 0.85, 0.0, 0.9, 30.0, 2.5), ('window', 0.85, 0.1, 0.9, 30.0, 2.5), ('window', 0.85, 0.1, 0.9, 1.5, 2.5),
       ('none entry', 0.996 ** 32, 0.0, 0.95, 10.0, 2.5), ('none entry', 0.996 ** 32, 0.3, 0.95, 2.0, 2.5),
       ('tab k=16 m=.9', 0.996 ** 16, 0.9, 0.9, 0.34, 2.5), ('tab k=16 m=.9 b1=0', 0.996 ** 16, 0.9, 0.0, 1.0, 2.5)]
for name, beta, m, b1, g, r in pts:
    e = eigs(beta, m, b1, g, r); z = e[np.abs(e).argmax()]
    zm = rho_mp(beta, m, b1, g, r)
    print('%-18s beta=%.6f m=%.2f beta1=%.2f g=%.2f r=%.2f : |z|max=%.6f (angle %.3f) ; 40-digit |z|max=%s ; simulated growth/step=%.6f' % (
        name, beta, m, b1, g, r, abs(z), abs(np.angle(z)), mp.nstr(abs(zm), 9), simulate(beta, m, b1, g, r)))
