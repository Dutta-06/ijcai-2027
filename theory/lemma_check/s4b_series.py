import sympy as sp
om, B1 = sp.symbols('omega beta_1', positive=True)
M = (1 + B1) / (1 - B1)
chi = sp.symbols('chi', positive=True)
sig = sp.sqrt(2 / (2 + (M**2 - 1) * chi))
V = (M - 1) * (1 + sig) / (2 * (M * sig - 1))
# series in chi first (robust), then chi = 1 - cos(omega)
Vchi = sp.series(V, chi, 0, 3).removeO()
c1 = sp.factor(sp.simplify(Vchi.coeff(chi, 1))); c2 = sp.factor(sp.simplify(Vchi.coeff(chi, 2)))
print('V = 1 + (%s) chi + (%s) chi^2 + ...' % (c1, c2), ' ; constant term', sp.simplify(Vchi.coeff(chi, 0)))
chis = om**2 / 2 - om**4 / 24
Vw = sp.expand(1 + c1 * chis + c2 * chis**2)
print('omega^2 coefficient:', sp.factor(sp.simplify(Vw.coeff(om, 2))), '  [claimed 1/(4(1-beta_1)^2)]')
w4 = sp.factor(sp.simplify(Vw.coeff(om, 4)))
print('omega^4 coefficient:', w4)
for b in (sp.Rational(1, 1000), sp.Rational(1, 2), sp.Rational(9, 10), sp.Rational(99, 100)):
    print('   beta1=%s -> %s' % (b, sp.N(w4.subs(B1, b), 10)))
# direct series the way s1_symbolic.py did it, to see whether sympy agrees with itself
Vdirect = V.subs(chi, 1 - sp.cos(om))
ser = sp.series(Vdirect, om, 0, 6).removeO()
print('direct sympy series omega^4 coeff:', sp.factor(sp.simplify(ser.coeff(om, 4))))
print('zero of omega^4 coefficient in beta_1:', sp.solve(sp.numer(sp.together(w4)), B1))
