"""Table of the derived margin X/x* (worst case over every gain for which the student alone is stable)."""
import math
from xscan import momentum_bound
ks = (1, 2, 4, 8, 16, 24, 32)
for tt in (0.04, 0.07):
    r = 0.1 / tt; xs = r - 1
    print(f"\ntau_t = {tt} (r = {r:.3f}, x* = {xs:.3f}); beta = 0.996^k")
    print("b1     " + "".join(f"{'k=' + str(k):>9}" for k in ks))
    print("1/beta " + "".join(f"{1 / 0.996 ** k:9.3f}" for k in ks))
    for b1 in (0.0, 0.5, 0.8, 0.9, 0.95):
        row = []
        for k in ks:
            beta = 0.996 ** k; X, kap, w = momentum_bound(beta, r, b1, n=40000)
            row.append("  no safe" if X >= 0.999 / (1 - beta) else f"{X / xs:9.3f}")
        print(f"{b1:<7}" + "".join(row))
    print("b1 = 0.9: worst gain and loop period (steps):")
    for k in ks:
        beta = 0.996 ** k; X, kap, w = momentum_bound(beta, r, 0.9, n=40000)
        lead = 1 / (beta - r * ((1 - beta) / 0.2) ** 2) if beta - r * ((1 - beta) / 0.2) ** 2 > 0 else float("nan")
        print(f"   k={k:<3} beta={beta:.4f} X/x*={X / xs:.3f} leading-order {lead:.3f} kappa*={kap:.2f} period={2 * math.pi / w:.0f}  standard rule x/x* = {0.1 / (1 - beta) / xs:.3f}  ours {(1 - 0.9 ** k) / (1 - beta) / xs:.2f}  fixed .5: {0.5 / (1 - beta) / xs:.2f}  fixed .8: {0.2 / (1 - beta) / xs:.2f}")
# unstable gain windows for the standard rule
import numpy as np
from margin_theory import rho
print("\nstudent gains for which the standard rule (m = 0.9) is unstable, b1 = 0.9, tau_t = 0.04:")
for k in (8, 12, 16, 20, 24):
    beta = 0.996 ** k; g = np.exp(np.linspace(np.log(1e-3), np.log(37.9), 3000)); bad = [q for q in g if rho(beta, 0.9, 2.5, q, 0.9) >= 1]
    print(f"   k={k}: x/x* = {0.1 / (1 - beta) / 1.5:.3f}  " + (f"unstable for kappa in [{min(bad):.3f}, {max(bad):.2f}]" if bad else "stable for every gain"))
