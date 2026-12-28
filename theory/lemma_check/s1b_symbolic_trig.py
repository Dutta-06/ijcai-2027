"""Re-do the three trig identities of item (iii) with t = tan(omega/2) (rational, exact)."""
import sympy as sp
t, b, m, b1, g, r = sp.symbols('t beta m beta_1 g_s r', positive=True)
cw = (1 - t**2) / (1 + t**2); sw = 2 * t / (1 + t**2)      # cos w, sin w ; tan(w/2)=t, cot(w/2)=1/t
z = cw + sp.I * sw
eb, em = 1 - b, 1 - m
chi = 1 - cw
mu = (1 + b1) / (1 - b1)
k = g * (1 - b1)
print('|z|^2 =', sp.simplify(cw**2 + sw**2))
print('1/(z-1) - (-1/2 - j/(2t)) =', sp.simplify(1 / (z - 1) - (-sp.Rational(1, 2) - sp.I / (2 * t))))
print('1-beta/z - (1-beta cos + j beta sin) =', sp.simplify(1 - b / z - (1 - b * cw + sp.I * b * sw)))
lhs = sp.simplify((1 - b / z) * (1 + em / (z - 1)))
re, im = sp.simplify(sp.re(sp.expand_complex(lhs))), sp.simplify(sp.im(sp.expand_complex(lhs)))
x = em / eb
print('Re - t Im of lhs - eb(1+beta x) =', sp.simplify(re - t * im - eb * (1 + b * x)))
print('   (for reference) Re lhs =', sp.factor(re), ';  Im lhs =', sp.factor(im))
H = k * z / ((z - 1) * (z - b1) + k * z)
print('1/H - claim =', sp.simplify(1 / H - (1 - mu * chi / g + sp.I * sw / g)))
print('tan(w/2) sin w - chi =', sp.simplify(t * sw - chi), ';  sin^2 - chi(2-chi) =', sp.simplify(sw**2 - chi * (2 - chi)))
Hc = sp.expand_complex(H)
Gam_def = sp.simplify(sp.re(Hc) - t * sp.im(Hc))
Gam_claim = (1 - (mu - 1) * chi / g) / ((1 - mu * chi / g)**2 + chi * (2 - chi) / g**2)
print('Gamma(def) - Gamma(closed form) =', sp.simplify(Gam_def - Gam_claim))
# full statement: any root on the unit circle => beta x = r Gamma - 1 ; check that
# Re - t*Im of [quartic/(z(z-1)Q)] equals eb(1+beta x) - eb r Gamma identically
quart = (z - b) * (z - m) * ((z - 1) * (z - b1) + k * z) - eb * r * k * z**2 * (z - 1)
ratio = sp.expand_complex(sp.simplify(quart / (z * (z - 1) * ((z - 1) * (z - b1) + k * z))))
comb = sp.simplify(sp.re(ratio) - t * sp.im(ratio))
print('Re-t Im of P/(z(z-1)Q) - eb[(1+beta x) - r Gamma] =', sp.simplify(comb - eb * ((1 + b * x) - r * Gam_claim)))
