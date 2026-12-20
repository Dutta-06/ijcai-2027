"""Discrete-time common-part loop with a momentum student.
Per step (order as in the training code):
  w_t = v_t - c_t
  mom_t = b1*mom_{t-1} + (1-b1)*(u_t - r*w_t)        (Adam first moment of the student's common-logit gradient)
  u_{t+1} = u_t - kappa*mom_t                         (student)
  v_{t+1} = beta*v_t + (1-beta)*u_{t+1}               (teacher EMA of the updated student)
  c_{t+1} = m*c_t + (1-m)*v_t                         (centre EMA of the teacher outputs of this step)
Characteristic polynomial: (z-beta)(z-m)[(z-1)(z-b1) + k z] - (1-beta) r k z^2 (z-1),  k = kappa(1-b1).
"""
import numpy as np

def rho(beta, m, r, kappa, b1):
    k = kappa * (1 - b1)
    A = np.polymul([1, -beta], [1, -m])
    S = np.polyadd(np.polymul([1, -1], [1, -b1]), [k, 0])
    P = np.polysub(np.polymul(A, S), (1 - beta) * r * k * np.array([1, -1, 0, 0]))
    return np.max(np.abs(np.roots(P)))

def rho_sim(beta, m, r, kappa, b1, T=4000):
    # direct simulation as a check of the polynomial
    u, mom, v, c = 1.0, 0.0, 1.0, 0.0
    hist = []
    for t in range(T):
        w = v - c
        mom = b1 * mom + (1 - b1) * (u - r * w)
        u_new = u - kappa * mom
        v_new = beta * v + (1 - beta) * u_new
        c = m * c + (1 - m) * v
        u, v = u_new, v_new
        hist.append(abs(v - c) + abs(u) + abs(mom))
    h = np.array(hist)
    return np.exp((np.log(h[-1] + 1e-300) - np.log(h[T // 2] + 1e-300)) / (T - 1 - T // 2))

def xcrit(beta, r, kappa, b1, n=4000):
    """smallest x above which the loop is stable for all larger x (scan from large x down)"""
    eb = 1 - beta
    xmax = (1 - 1e-9) / eb
    xs = np.linspace(xmax, 0.02, n)
    last = None
    for x in xs:
        m = 1 - x * eb
        if rho(beta, m, r, kappa, b1) >= 1 - 1e-12:
            return last if last is not None else np.inf   # unstable even at the largest x
        last = x
    return 0.0

if __name__ == "__main__":
    r = 2.5; xs_ = r - 1
    # 1) polynomial vs simulation
    for (beta, x, kappa, b1) in [(0.938, 1.61, 0.3, 0.9), (0.938, 2.2, 0.3, 0.9), (0.88, 2.0, 1.0, 0.9), (0.996, 1.4, 0.5, 0.9), (0.938, 1.7, 1.0, 0.0)]:
        m = 1 - x * (1 - beta)
        print(f"check beta={beta} x={x} kappa={kappa} b1={b1}: poly rho={rho(beta, m, r, kappa, b1):.5f} sim rho={rho_sim(beta, m, r, kappa, b1):.5f}")
    # 2) boundary vs kappa
    kap = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]
    for b1 in (0.0, 0.9):
        print(f"\n== b1 = {b1}: x_crit/x*  (x* = {xs_})")
        print("beta     1/beta  " + " ".join(f"k={k:<5}" for k in kap))
        for beta in (0.996, 0.99, 0.97, 0.95, 0.938, 0.88):
            row = []
            for k in kap:
                if b1 == 0.0 and k >= 2.0: row.append("   -  "); continue
                xc = xcrit(beta, r, k, b1)
                row.append(f"{xc / xs_:6.3f}")
            print(f"{beta:<8} {1 / beta:6.3f}  " + " ".join(row))
