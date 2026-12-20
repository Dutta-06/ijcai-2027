"""Symbolic checks for the momentum-margin appendix."""
import sympy as sp
z, be, m, ka, r, b1, x, w = sp.symbols("z beta m kappa r beta1 x omega", positive=True)
eb = 1 - be

# (0) characteristic polynomial of the four-state map (mom, u, v, c) with the worker's update order
#   mom' = b1 mom + (1-b1)(u - r(v - c));  u' = u - kappa mom';  v' = beta v + (1-beta) u';  c' = m c + (1-m) v
A = sp.zeros(4, 4)
momrow = [b1, (1 - b1), -(1 - b1) * r, (1 - b1) * r]                      # mom' in terms of (mom, u, v, c)
urow = [-ka * momrow[0], 1 - ka * momrow[1], -ka * momrow[2], -ka * momrow[3]]
vrow = [eb * urow[0], eb * urow[1], be + eb * urow[2], eb * urow[3]]
crow = [0, 0, 1 - m, m]
A = sp.Matrix([momrow, urow, vrow, crow])
cp = sp.expand((z * sp.eye(4) - A).det())
k = ka * (1 - b1)
claim = sp.expand((z - be) * (z - m) * ((z - 1) * (z - b1) + k * z) - eb * r * k * z**2 * (z - 1))
print("(0) characteristic polynomial matches the stated quartic:", sp.simplify(cp - claim) == 0)

# (a) no momentum: cubic P(z) = (z-beta)(z-m)(z-a) - eb r kappa z (z-1), a = 1-kappa; Jury conditions
a = 1 - ka
P = sp.expand((z - be) * (z - m) * (z - a) - eb * r * ka * z * (z - 1))
c3, c2, c1, c0 = [sp.Poly(P, z).coeff_monomial(z**i) for i in (3, 2, 1, 0)]
print("(a) leading coefficient:", sp.simplify(c3), "  P(1) =", sp.factor(P.subs(z, 1)), "  -P(-1) =", sp.factor(-P.subs(z, -1)), "  c0 =", sp.factor(c0))
jury4 = sp.factor(sp.simplify((1 - c0**2) - (c1 - c0 * c2)))             # 1 - c0^2 - (c1 - c0 c2) > 0
jury4b = sp.factor(sp.simplify((1 - c0**2) + (c1 - c0 * c2)))
print("    1 - c0^2 - (c1 - c0 c2) =", jury4)
print("    1 - c0^2 + (c1 - c0 c2) =", jury4b)
closed = (1 - be * m) * (1 - be * a) * (1 - m * a) - eb * ka * r * (1 - be * m * a)
print("    closed form (1-bm)(1-ba)(1-ma) - eb kappa r (1-bma) equals 1 - c0^2 - (c1 - c0 c2):", sp.simplify(jury4 - closed) == 0, "| equals the + version:", sp.simplify(jury4b - closed) == 0)

# (a') at x > x*/beta the closed form is positive for every kappa in (0, 1]:  write m = 1 - eb x
cl = sp.expand(closed.subs(m, 1 - eb * x))
lim = sp.factor(sp.simplify(cl.subs(x, (r - 1) / be)))
print("(a') closed form at x = x*/beta:", lim)
print("     derivative in x at fixed kappa:", sp.factor(sp.diff(cl, x)))

# (b) Gamma = Re H - tan(w/2) Im H in closed form, and the boundary relation
c, mu, q = sp.symbols("c mu q", positive=True)        # c = 1 - cos w, q = 1/kappa
s2 = c * (2 - c)                                       # sin^2 w
invH_re, invH_im_over_s = 1 - mu * c * q, q            # 1/H = (1 - mu c q) + j sin(w) q
den = invH_re**2 + s2 * invH_im_over_s**2
# Re H = invH_re/den ; Im H = -sin(w) q/den ; tan(w/2) = (1 - cos w)/sin w = c/sin w  ->  tan(w/2) Im H = -c q/den
Gam = sp.simplify((invH_re + c * q) / den)
print("(b) Gamma =", sp.factor(Gam), "  matches [1-(mu-1)c q]/[(1-mu c q)^2 + c(2-c) q^2]:", sp.simplify(Gam - (1 - (mu - 1) * c * q) / ((1 - mu * c * q)**2 + c * (2 - c) * q**2)) == 0)

# (c) sup over the gain: stationary points of Gamma in q
num = sp.together(sp.diff(Gam, q)).as_numer_denom()[0]
sols = sp.solve(sp.Eq(sp.expand(num), 0), q)
print("(c) stationary gains q = 1/kappa:", [sp.simplify(s_) for s_ in sols])
sig = sp.sqrt(2 / (2 + (mu**2 - 1) * c)); Gsup = (mu - 1) * (1 + sig) / (2 * (mu * sig - 1))
for s_ in sols:
    val = sp.simplify(Gam.subs(q, s_))
    ok = all(abs(sp.N((val - Gsup).subs({mu: mv, c: cv}))) < 1e-9 for mv, cv in ((19, 0.003), (9, 0.01), (39, 0.0005), (3, 0.2)))
    print("    value at this stationary point equals the closed form sup:", ok, "  (numeric at mu=19, c=.003:", sp.N(val.subs({mu: 19, c: 0.003})), "vs", sp.N(Gsup.subs({mu: 19, c: 0.003})), ")")
# worst gain and expansion
qs = [s_ for s_ in sols if sp.N(s_.subs({mu: 19, c: 0.003})) > 0]
print("    worst gain kappa* at small c:", [sp.simplify(sp.series(1 / s_, c, 0, 1).removeO()) for s_ in qs], "  (2(1-b1) = 4/(mu+1))")
print("    expansion of the sup:", sp.series(Gsup, c, 0, 2))
