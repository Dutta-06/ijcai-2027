"""Symbolic checks for items 1-5a of the lemma (independent re-derivation)."""
import sympy as sp

b, m, b1, g, r, z = sp.symbols('beta m beta_1 g_s r z')
eb, em = 1 - b, 1 - m
k = g * (1 - b1)

# ---------------- item 1: map and characteristic polynomial ----------------
h, u, v, c = sp.symbols('h u v c')
hp = b1 * h + (1 - b1) * (u - r * (v - c))
up = u - g * hp
vp = b * v + eb * up
cp = m * c + em * v
A = sp.Matrix([[sp.diff(e, s) for s in (h, u, v, c)] for e in (hp, up, vp, cp)])
char = sp.expand((z * sp.eye(4) - A).det())
stated = sp.expand((z - b) * (z - m) * ((z - 1) * (z - b1) + k * z) - eb * r * k * z**2 * (z - 1))
print('(i) det(zI-A) - stated quartic =', sp.simplify(char - stated))

# student alone: v, c fixed -> 2x2 map on (h,u)
A2 = A[:2, :2]
char2 = sp.expand((z * sp.eye(2) - A2).det())
print('student alone char poly:', sp.factor(char2), '| minus [(z-1)(z-b1)+kz]:',
      sp.simplify(char2 - ((z - 1) * (z - b1) + k * z)))
# Jury for quadratic z^2 + p z + q: |q|<1, 1+p+q>0, 1-p+q>0
p2 = sp.Poly(char2, z).all_coeffs()
print('  q =', p2[2], ';  P(1) =', sp.factor(char2.subs(z, 1)), ';  P(-1) =', sp.factor(char2.subs(z, -1)))

# ---------------- item 2: beta_1 = 0 ----------------
a = sp.symbols('a')
quart0 = sp.expand(stated.subs(b1, 0))
cubic = sp.expand((z - b) * (z - m) * (z - a) - eb * g * r * z * (z - 1))
print('(ii) quartic(beta1=0) - z*cubic(a=1-g) =', sp.simplify(quart0 - z * cubic.subs(a, 1 - g)))
cub = cubic.subs(g, 1 - a)
co = sp.Poly(cub, z).all_coeffs()
c2, c1, c0 = co[1], co[2], co[3]
gs = 1 - a
print('  value at 1:', sp.factor(cub.subs(z, 1)), '  [claimed g eb em]')
print('  value at -1 minus claim:', sp.simplify(cub.subs(z, -1) - (-(1 + b) * (1 + m) * (1 + a) - 2 * eb * gs * r)))
print('  c0 + beta m a =', sp.simplify(c0 + b * m * a))
plus_claim = (1 - b**2 * m**2 * a**2) + b * m * (1 - b * a) + b * a * (1 - m * a) + m * a * (1 - b * m) + eb * gs * r * (1 - b * m * a)
F = (1 - b * m) * (1 - b * a) * (1 - m * a) - eb * gs * r * (1 - b * m * a)
print('  plus identity diff :', sp.simplify(1 - c0**2 + c1 - c0 * c2 - plus_claim))
print('  minus identity diff:', sp.simplify(1 - c0**2 - c1 + c0 * c2 - F))
Fm = sp.Poly(sp.expand(F), m)
print('  deg_m F =', Fm.degree(), ' leading coeff:', sp.factor(Fm.all_coeffs()[0]), ' [claimed beta a (1-beta a)]')
print('  F(m=1) minus claim:', sp.simplify(F.subs(m, 1) - (-eb * gs * (r - 1) * (1 - b * a))))
mstar = 1 - eb * (r - 1) / b
print('  F(m*) minus claim :', sp.simplify(F.subs(m, mstar) - r * (r - 1) * eb**3 * (1 - gs) / b),
      '   [claim r(r-1)eb^3(1-g_s)/beta; note 1-g_s = a]')
F1 = sp.expand(F.subs(a, 0))
print('  F at g_s=1:', sp.factor(F1), ' root in m:', sp.solve(F1, m), ' m* =', sp.simplify(mstar))

# ---------------- item 3 ----------------
w = sp.symbols('omega', positive=True)
ej = sp.exp(sp.I * w)
Q = (z - 1) * (z - b1) + k * z
H = k * z / Q
lhs = (1 - b / z) * (1 + em / (z - 1))
print('(iii) division step: stated/(z(z-1)Q) - [lhs - eb r H] =',
      sp.simplify(stated / (z * (z - 1) * Q) - (lhs - eb * r * H)))
inv = 1 / (ej - 1)
print('  1/(z-1) identity:', sp.simplify(sp.expand_complex(inv - (-sp.Rational(1, 2) - sp.I / 2 * sp.cot(w / 2)))))
print('  1-beta/z identity:', sp.simplify(sp.expand_complex((1 - b / ej) - (1 - b * sp.cos(w) + sp.I * b * sp.sin(w)))))
L = sp.expand_complex(lhs.subs(z, ej))
bb, mm, ww = sp.symbols('bb mm ww', real=True)
Lr = (1 - bb * sp.cos(ww) + sp.I * bb * sp.sin(ww)) * (1 + (1 - mm) * (-sp.Rational(1, 2) - sp.I / 2 * sp.cot(ww / 2)))
comb = sp.re(sp.expand(Lr)) - sp.tan(ww / 2) * sp.im(sp.expand(Lr))
x_ = (1 - mm) / (1 - bb)
print('  Re - tan(w/2) Im of lhs minus eb(1+beta x):', sp.simplify(sp.trigsimp(comb - (1 - bb) * (1 + bb * x_))))
# 1/H
gg, bb1 = sp.symbols('gg bb1', positive=True)
mu = (1 + bb1) / (1 - bb1)
chi = 1 - sp.cos(ww)
zz = sp.cos(ww) + sp.I * sp.sin(ww)
kk = gg * (1 - bb1)
invH = sp.expand(((zz - 1) * (zz - bb1) + kk * zz) / (kk * zz))
invH_claim = 1 - mu * chi / gg + sp.I * sp.sin(ww) / gg
print('  1/H minus claim:', sp.simplify(sp.expand_complex(invH - invH_claim)))
Hc = 1 / invH_claim
Gam_def = sp.re(sp.expand_complex(Hc)) - sp.tan(ww / 2) * sp.im(sp.expand_complex(Hc))
Gam_claim = (1 - (mu - 1) * chi / gg) / ((1 - mu * chi / gg)**2 + chi * (2 - chi) / gg**2)
print('  Gamma (def) minus closed form:', sp.simplify(sp.trigsimp(sp.simplify(Gam_def - Gam_claim))))

# ---------------- item 4 ----------------
s, M, X_ = sp.symbols('s mu chi', positive=True)   # s = 1/g_s
Gam = (1 - (M - 1) * X_ * s) / ((1 - M * X_ * s)**2 + X_ * (2 - X_) * s**2)
dG = sp.together(sp.diff(Gam, s))
num = sp.expand(sp.numer(dG))
print('(iv) numerator of dGamma/ds as poly in s:', sp.Poly(num, s).all_coeffs())
sig = sp.sqrt(2 / (2 + (M**2 - 1) * X_))
for sgn in (-1, 1):
    root = (1 + sgn * sig) / ((M - 1) * X_)
    print('   numerator at s=(1%+d*sigma)/((mu-1)chi):' % sgn, sp.simplify(num.subs(s, root)))
val = sp.simplify(Gam.subs(s, (1 - sig) / ((M - 1) * X_)))
claim = (M - 1) * (1 + sig) / (2 * (M * sig - 1))
print('   Gamma at smaller root minus claim:', sp.simplify(val - claim))
val2 = sp.simplify(Gam.subs(s, (1 + sig) / ((M - 1) * X_)))
print('   Gamma at larger root:', sp.simplify(val2), ' vs -(mu-1)(1-sigma)/(2(mu sigma+1)) diff:',
      sp.simplify(val2 + (M - 1) * (1 - sig) / (2 * (M * sig + 1))))
om, B1 = sp.symbols('omega beta_1', positive=True)
claim_w = claim.subs({X_: 1 - sp.cos(om), M: (1 + B1) / (1 - B1)})
ser = sp.series(claim_w, om, 0, 6).removeO()
print('   series in omega:', sp.simplify(sp.factor(ser.coeff(om, 0))), '+',
      sp.factor(sp.simplify(ser.coeff(om, 2))), 'w^2 +', sp.factor(sp.simplify(ser.coeff(om, 4))), 'w^4')
print('   odd coefficients:', sp.simplify(ser.coeff(om, 1)), sp.simplify(ser.coeff(om, 3)), sp.simplify(ser.coeff(om, 5)))

# ---------------- item 5a ----------------
D = (z - b) * (z - m) * (z - 1) * (z - b1)
kk_ = sp.symbols('k')
N = z * ((z - b) * (z - m) - eb * r * z * (z - 1))
print('(5a) stated - (D + kN) =', sp.simplify(stated - (D + k * N)))
# quadratic in m of Im(D conj N): treat z, zbar independent
zb = sp.symbols('zbar')
Dn = D
Nb = zb * ((zb - b) * (zb - m) - eb * r * zb * (zb - 1))
expr = sp.expand(Dn * Nb - D.subs(z, zb) * N)      # = 2j Im(D conj N) when zbar = conj(z)
print('(5b) degree in m of D*conj(N) - conj(D)*N :', sp.Poly(expr, m).degree())
