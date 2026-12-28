"""Item (iv): maximum of Gamma over the gain; shape in s=1/g; expansion."""
import numpy as np
rng = np.random.default_rng(5)

def Gamma_s(s, chi, mu):
    return (1 - (mu - 1) * chi * s) / ((1 - mu * chi * s) ** 2 + chi * (2 - chi) * s ** 2)

worst_loc = worst_val = 0; shape_fail = 0; n = 0; outside = 0; gmin_ratio = np.inf; gmax_ratio = 0
for trial in range(4000):
    b1 = rng.choice([rng.uniform(1e-4, 0.999), 1 - 10 ** rng.uniform(-4, -1), 10 ** rng.uniform(-6, -2)])
    w = rng.choice([rng.uniform(1e-3, np.pi - 1e-3), 10 ** rng.uniform(-4, 0), np.pi - 10 ** rng.uniform(-4, 0)])
    mu = (1 + b1) / (1 - b1); chi = 1 - np.cos(w)
    sig = np.sqrt(2 / (2 + (mu ** 2 - 1) * chi))
    s1 = (1 - sig) / ((mu - 1) * chi); s2 = (1 + sig) / ((mu - 1) * chi)
    if 1 - sig < 1e-9:      # formula loses all digits in floating point (cancellation), skip
        continue
    val_claim = (mu - 1) * (1 + sig) / (2 * (mu * sig - 1))
    # brute force over s on a grid spanning [0, 50 s2] (log + linear)
    s = np.unique(np.concatenate([np.linspace(0, 3 * s2, 200001), np.geomspace(s1 * 1e-6, s2 * 1e4, 200001)]))
    G = Gamma_s(s, chi, mu)
    i = np.argmax(G)
    # local refinement around the grid maximum
    ss = np.linspace(s[max(i - 1, 0)], s[min(i + 1, len(s) - 1)], 20001); GG = Gamma_s(ss, chi, mu)
    s_bf = ss[np.argmax(GG)]; v_bf = GG.max()
    worst_loc = max(worst_loc, abs(s_bf - s1) / s1); worst_val = max(worst_val, abs(v_bf - val_claim) / val_claim)
    # shape: G(0)=1, increasing on (0,s1), decreasing on (s1,s2), increasing on (s2,inf), negative min at s2, ->0-
    lin = np.linspace(0, 3 * s2, 30001); Gl = Gamma_s(lin, chi, mu); d = np.diff(Gl)
    up1 = np.all(d[lin[1:] < s1 * (1 - 1e-3)] > 0); dn = np.all(d[(lin[:-1] > s1 * (1 + 1e-3)) & (lin[1:] < s2 * (1 - 1e-3))] < 0)
    up2 = np.all(d[lin[:-1] > s2 * (1 + 1e-3)] > 0)
    neg_min = Gamma_s(s2, chi, mu) < 0 and abs(Gl.min() - Gamma_s(s2, chi, mu)) < 1e-6 * abs(Gl.min()) + 1e-12
    tail = Gamma_s(s2 * 1e6, chi, mu)
    if not (up1 and dn and up2 and neg_min and abs(Gl[0] - 1) < 1e-15 and tail < 0 and abs(tail) < 1e-3 * abs(Gamma_s(s2, chi, mu)) + 1e-9):
        shape_fail += 1
    gstar = 1 / s1
    if not (0 < gstar < 2 * mu): outside += 1
    gmin_ratio = min(gmin_ratio, gstar / (2 * (1 - b1))); gmax_ratio = max(gmax_ratio, gstar / (2 * mu))
    n += 1
print('tested', n, '(beta1, omega) pairs over beta1 in (0,1), omega in (0,pi)')
print('  max rel. error of argmax location vs (1-sigma)/((mu-1)chi): %.2e ; of max value vs closed form: %.2e' % (worst_loc, worst_val))
print('  shape description failures:', shape_fail, ' ; maximiser outside (0, 2mu):', outside)
print('  g*/(2(1-beta1)) min = %.6f (->1 as omega->0) ; g*/(2mu) max = %.6f (->1 as omega->pi)' % (gmin_ratio, gmax_ratio))

# expansion
print('expansion check: [V - 1 - w^2/(4(1-b1)^2)] / w^4   vs  (1+b1)/(16(1-b1)^4)')
import mpmath as mp
mp.mp.dps = 50
def V(w, b1):
    mu = (1 + b1) / (1 - b1); chi = 1 - mp.cos(w); sig = mp.sqrt(2 / (2 + (mu ** 2 - 1) * chi))
    return (mu - 1) * (1 + sig) / (2 * (mu * sig - 1))
for b1 in ['0.001', '0.5', '0.9', '0.99']:
    b1 = mp.mpf(b1)
    row = []
    for w in ['1e-2', '1e-3', '1e-4', '1e-5']:
        w = mp.mpf(w)
        row.append(mp.nstr((V(w, b1) - 1 - w ** 2 / (4 * (1 - b1) ** 2)) / w ** 4, 8))
    print('  beta1=%s:' % mp.nstr(b1, 4), row, ' predicted', mp.nstr((1 + b1) / (16 * (1 - b1) ** 4), 8))
print('accuracy of the two-term expansion at finite omega (beta1=0.9):')
for per in [1300, 300, 87, 36, 20, 10]:
    w = 2 * mp.pi / per; b1 = mp.mpf('0.9')
    ex = V(w, b1); ap = 1 + w ** 2 / (4 * (1 - b1) ** 2)
    print('  period %5d: omega=%.4f  exact max Gamma=%.5f  1+w^2/(4(1-b1)^2)=%.5f  ratio approx/exact=%.4f' % (per, w, ex, ap, ap / ex))
print('beta1 -> 0 limit: g* -> 2 and V -> 2/(2-chi)=sec^2(w/2):')
for w in [0.1, 1.0, 3.0]:
    b1 = mp.mpf('1e-12'); mu = (1 + b1) / (1 - b1); chi = 1 - mp.cos(w); sig = mp.sqrt(2 / (2 + (mu ** 2 - 1) * chi))
    print('   w=%.1f  g*=%s  V=%s  sec^2(w/2)=%s  [1+w^2/4=%s]' % (w, mp.nstr((mu - 1) * chi / (1 - sig), 10), mp.nstr(V(w, b1), 10), mp.nstr(1 / mp.cos(mp.mpf(w) / 2) ** 2, 10), mp.nstr(1 + mp.mpf(w) ** 2 / 4, 10)))
