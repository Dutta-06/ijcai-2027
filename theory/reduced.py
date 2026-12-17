# Check: reduced slow system vs full 3x3 continuous-time Routh-Hurwitz boundary for the common mode.
import numpy as np
def full_ok(gs, gt, eb, em):
    a2 = gs + eb + em; a1 = eb * (gs - gt) + gs * em + eb * em; a0 = gs * eb * em
    return a2 > 0 and a1 > 0 and a2 * a1 > a0
for gs in (1e-1, 1e-2, 1e-3):
    for r in (1.43, 2.5):
        eb = 1e-3
        ems = np.logspace(-6, 0, 4000); crit = min(e for e in ems if full_ok(gs, r * gs, eb, e))
        print(f"g_s={gs:<6} r={r}: exact 1-m* = {crit:.2e}   reduced eb(r-1) = {eb*(r-1):.2e}   ratio {crit/(eb*(r-1)):.3f}")
