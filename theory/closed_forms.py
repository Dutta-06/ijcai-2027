"""Numerical checks of the closed forms (light)."""
import numpy as np
from margin_theory import rho
# (a) no momentum: stable iff eps_b*kappa*r < (1-bm)(1-ba)(1-ma)/(1-bma), a = 1-kappa  [= (1-bm)*kappa*(1 + eb*em*(1-kappa)/(kappa*(1-bm+bm*kappa)))]
rng = np.random.default_rng(0); bad = 0; n = 0
for _ in range(4000):
    beta = rng.uniform(0.85, 0.999); m = rng.uniform(0.3, 0.999); kappa = rng.uniform(0.02, 1.0); r = rng.uniform(1.2, 4.0)
    a = 1 - kappa; lhs = (1 - beta) * kappa * r; rhs = (1 - beta * m) * (1 - beta * a) * (1 - m * a) / (1 - beta * m * a)
    if abs(lhs - rhs) / rhs < 1e-3: continue
    n += 1; bad += (lhs < rhs) != (rho(beta, m, r, kappa, 0.0) < 1)
print(f"(a) closed-form stability condition without momentum: {n - bad}/{n} random cases agree with the roots")
# (b) boundary relation x*beta = r*Gamma - 1 with Gamma = Re H - tan(w/2) Im H, and sup over kappa of Gamma
def Gamma(w, kappa, b1):
    mu = (1 + b1) / (1 - b1); c = 1 - np.cos(w)
    return (1 - (mu - 1) * c / kappa) / ((1 - mu * c / kappa) ** 2 + c * (2 - c) / kappa ** 2)
def Gsup(w, b1):
    mu = (1 + b1) / (1 - b1); c = 1 - np.cos(w); s = np.sqrt(2 / (2 + (mu * mu - 1) * c))
    return (mu - 1) * (1 + s) / (2 * (mu * s - 1))
ks = np.exp(np.linspace(np.log(1e-3), np.log(37.9), 200000))
for b1 in (0.5, 0.9, 0.95):
    for w in (0.01, 0.05, 0.1, 0.2):
        print(f"(b) b1={b1} w={w}: brute-force max over kappa of Gamma = {Gamma(w, ks, b1).max():.5f}   closed form = {Gsup(w, b1):.5f}   leading order 1 + w^2/(4(1-b1)^2) = {1 + w * w / (4 * (1 - b1) ** 2):.5f}")
from fastbound import crossings
for beta, kappa, b1, r in [(0.938, 0.35, 0.9, 2.5), (0.88, 0.76, 0.9, 2.5), (0.95, 1.0, 0.0, 2.5), (0.97, 0.25, 0.9, 2.0)]:
    x, w = max(crossings(beta, r, kappa, b1))
    print(f"(c) beta={beta} kappa={kappa} b1={b1}: boundary x={x:.4f} at w={w:.4f};  (r*Gamma - 1)/beta = {(r * Gamma(w, kappa, b1) - 1) / beta:.4f}")
print("(d) leading-order bound x*/(beta - r (eps_b/(2(1-b1)))^2) vs exact worst case (b1 = 0.9, r = 2.5):")
from fastbound import robust
for beta in (0.996, 0.99, 0.98, 0.97, 0.96, 0.95, 0.938):
    eb = 1 - beta
    print(f"    beta={beta}: leading order {1 / (beta - 2.5 * (eb / 0.2) ** 2):.3f}   exact {robust(beta, 2.5, 0.9)[0] / 1.5:.3f}")
