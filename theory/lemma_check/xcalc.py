"""Two independent computations of the required ratio X.
 A: the text's route (for each w solve the quadratic in m, k=-D/N), my own implementation.
 B: brute force on the 4x4 map: for each gain scan m for the first loss of stability (eigenvalues), bisect, maximise over gains."""
import numpy as np
from common import specrad, eigs

# ------------------------------------------------------------------ A
def crossings(w, beta, beta1, r):
    """for an array w: the two roots m of Im(D conj N)=0 and the corresponding k=-D/N.
    returns m (2,n) complex, k (2,n) complex"""
    w = np.asarray(w, float); z = np.exp(1j * w); eb = 1 - beta
    D1 = (z - beta) * (z - 1) * (z - beta1)
    N1 = z * (z - beta); N2 = -eb * r * z ** 2 * (z - 1)
    A = (D1 * np.conj(N1)).imag
    B = D1 * np.conj(N2)
    c2 = A; c1 = -2 * A * np.cos(w) - B.imag; c0 = A + (z * B).imag
    disc = (c1 ** 2 - 4 * c2 * c0).astype(complex)
    sq = np.sqrt(disc)
    # numerically stable roots
    q = -0.5 * (c1 + np.where(c1 >= 0, 1, -1) * sq)
    with np.errstate(divide='ignore', invalid='ignore'):
        m1 = q / c2; m2 = c0 / q
    m = np.stack([m1, m2])
    Dv = (z - beta) * (z - m) * (z - 1) * (z - beta1)
    Nv = z * ((z - beta) * (z - m) - eb * r * z * (z - 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        k = -Dv / Nv
    return m, k

def X_A(beta, beta1, r, kmax=None, m_lo=0.0, n=400001, zoom=4, wgrid=None):
    """max of x=(1-m)/eb over crossing points with m in [m_lo,1), 0<k<kmax (default 2(1+beta1))."""
    if kmax is None:
        kmax = 2 * (1 + beta1)
    eb = 1 - beta
    w = np.concatenate([np.linspace(1e-6, np.pi - 1e-6, n), np.geomspace(1e-7, 1.0, n // 4)]) if wgrid is None else wgrid
    best = None
    for it in range(zoom + 1):
        m, k = crossings(w, beta, beta1, r)
        ok = (np.abs(m.imag) < 1e-9 * (1 + np.abs(m.real))) & (m.real >= m_lo) & (m.real < 1) & (k.real > 0) & (k.real < kmax) & np.isfinite(k.real)
        if not ok.any():
            return dict(X=np.nan, w=np.nan, g=np.nan, m=np.nan, n_ok=0)
        x = np.where(ok, (1 - m.real) / eb, -np.inf)
        i = np.unravel_index(np.argmax(x), x.shape)
        best = dict(X=x[i], w=np.broadcast_to(w, x.shape)[i], g=k.real[i] / (1 - beta1), m=m.real[i], n_ok=int(ok.sum()),
                    k_imag=abs(k.imag[i]))
        ws = np.sort(w); j = np.searchsorted(ws, best['w'])
        lo = ws[max(j - 3, 0)]; hi = ws[min(j + 3, len(ws) - 1)]
        w = np.linspace(lo, hi, 20001)
    return best

# ------------------------------------------------------------------ B
def first_unstable_x(beta, beta1, r, g, nscan=150, nbis=45, m_grid=None):
    """for an array of gains: largest x (smallest m in [0,1)) at which the map is not stable.
    returns x_c (nan if stable on the whole scan), m_c, flag_unstable_at_m0, n_bands (number of stable->unstable switches along m)"""
    g = np.atleast_1d(np.asarray(g, float))
    eb = 1 - beta
    if m_grid is None:
        # uniform in m plus refinement near 1
        m_grid = np.unique(np.concatenate([np.linspace(0, 1, nscan, endpoint=False), 1 - np.geomspace(1e-6, 0.2, 30)]))
    G, Mg = np.meshgrid(g, m_grid, indexing='ij')
    st = specrad(beta, Mg, beta1, G, r) < 1                 # (ng, nm)
    unstable0 = ~st[:, 0]
    switches = (st[:, :-1] & ~st[:, 1:]).sum(1) + unstable0     # number of unstable bands entered when m increases
    any_un = (~st).any(1)
    idx = np.argmax(~st, axis=1)                             # first unstable index
    lo = np.where(idx > 0, m_grid[np.maximum(idx - 1, 0)], 0.0); hi = m_grid[idx]
    need = any_un & ~unstable0
    lo_, hi_ = lo.copy(), hi.copy()
    for _ in range(nbis):
        mid = 0.5 * (lo_ + hi_)
        s = specrad(beta, mid, beta1, g, r) < 1
        lo_ = np.where(s, mid, lo_); hi_ = np.where(s, hi_, mid)
    mc = np.where(need, 0.5 * (lo_ + hi_), np.where(unstable0, 0.0, np.nan))
    xc = (1 - mc) / eb
    return xc, mc, unstable0, switches, st, m_grid

def X_B(beta, beta1, r, ng=140, zoom=4, gmin=1e-4, verbose=False):
    mu = (1 + beta1) / (1 - beta1)
    gmax = 2 * mu * (1 - 1e-9)
    g = np.unique(np.concatenate([np.geomspace(gmin, gmax, ng), np.linspace(gmin, gmax, ng // 2)]))
    xc, mc, un0, sw, st, mg = first_unstable_x(beta, beta1, r, g)
    info = dict(unstable_at_m0=bool(un0.any()), g_unstable_m0=(g[un0].min(), g[un0].max()) if un0.any() else None,
                max_bands=int(sw.max()), frac_m_with_some_unstable_gain=float((~st).any(0).mean()),
                every_m_has_unstable_gain=bool((~st).any(0).all()))
    if np.all(np.isnan(xc)):
        info.update(X=np.nan); return info
    i = np.nanargmax(xc)
    for _ in range(zoom):
        lo = g[max(i - 2, 0)]; hi = g[min(i + 2, len(g) - 1)]
        g = np.linspace(lo, hi, 41)
        # bisection only in a bracket around the current estimate, verified by a local scan
        xc, mc, un0, sw, st2, mg2 = first_unstable_x(beta, beta1, r, g, nscan=120)
        i = np.nanargmax(xc)
    ev = eigs(beta, mc[i], beta1, g[i], r)
    zc = ev[np.argmin(np.abs(np.abs(ev) - 1))]
    info.update(X=xc[i], g=g[i], m=mc[i], w=abs(np.angle(zc)), g_at_edge=bool(i == len(g) - 1 or i == 0))
    return info
