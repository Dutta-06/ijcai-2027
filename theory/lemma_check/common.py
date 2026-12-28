"""Independent helpers: the 4x4 map built directly from the update equations."""
import numpy as np

def A_matrix(beta, m, beta1, g, r):
    """State (h,u,v,c).  h+=b1 h+(1-b1)(u-r(v-c)); u+=u-g h+; v+=beta v+eb u+; c+=m c+em v."""
    beta, m, beta1, g, r = np.broadcast_arrays(*[np.asarray(a, float) for a in (beta, m, beta1, g, r)])
    A = np.zeros(beta.shape + (4, 4))
    hrow = np.stack([beta1, 1 - beta1, -(1 - beta1) * r, (1 - beta1) * r], -1)
    urow = -g[..., None] * hrow
    urow[..., 1] += 1.0
    vrow = (1 - beta)[..., None] * urow
    vrow[..., 2] += beta
    A[..., 0, :] = hrow
    A[..., 1, :] = urow
    A[..., 2, :] = vrow
    A[..., 3, 2] = 1 - m
    A[..., 3, 3] = m
    return A

def eigs(beta, m, beta1, g, r):
    return np.linalg.eigvals(A_matrix(beta, m, beta1, g, r))

def specrad(beta, m, beta1, g, r):
    return np.abs(eigs(beta, m, beta1, g, r)).max(-1)

def quartic_coeffs(beta, m, beta1, g, r):
    """Stated quartic, coefficients highest first (used only where the lemma's own formula is tested)."""
    k = g * (1 - beta1); eb = 1 - beta
    p1 = np.polymul([1, -beta], [1, -m])
    q = np.polyadd(np.polymul([1, -1], [1, -beta1]), [k, 0])
    return np.polysub(np.polymul(p1, q), eb * r * k * np.array([1, -1, 0, 0]))
