"""Which leading-order coefficient is right?  X/x* = 1/(beta - r Q eb^2) + higher order;  candidates Q = 1/(4(1-b1)^2) and ((1+b1)/(4(1-b1)))^2."""
import numpy as np
from fastbound import robust, crossings
for b1 in (0.5, 0.8, 0.9):
    for r in (2.5, 1.6667):
        xs = r - 1
        for eb in (0.001, 0.002, 0.004, 0.008, 0.016):
            beta = 1 - eb; X, ks = robust(beta, r, b1); w = max(crossings(beta, r, ks, b1))[1]
            Q = (beta - xs / X) / (r * eb * eb)
            print(f"b1={b1} r={r:.3f} eb={eb}: X/x*={X / xs:.6f} 1/beta={1 / beta:.6f}  implied Q={Q:8.3f}  [1/(4(1-b1)^2)={1 / (4 * (1 - b1) ** 2):.3f}, ((1+b1)/(4(1-b1)))^2={((1 + b1) / (4 * (1 - b1))) ** 2:.3f}]  kappa*={ks:.3f} [2(1-b1)={2 * (1 - b1):.3f}, 4(1-b1)/(1+b1)={4 * (1 - b1) / (1 + b1):.3f}]  w*^2/(eb^2 x)={w * w / (eb * eb * X):.3f}")
