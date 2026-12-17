# Discrete-time 3-state common block: student fraction a per step, teacher EMA kappa, centring eps = x*kappa.
import numpy as np
def stable(a,kappa,x,r):
    eps=x*kappa
    # u+ = u + a(-u + r(v-c)); v+ = (1-k)v + k u+; c+ = (1-eps)c + eps v
    A=np.array([[1-a, a*r, -a*r],[0,0,0],[0,0,1-eps]],float)
    A[1]=kappa*A[0]; A[1,1]+=1-kappa
    A[2,1]+=eps
    return max(abs(np.linalg.eigvals(A)))<1
def boundary(a,kappa,r):
    xs=np.linspace(0.01,10,2000)
    st=[stable(a,kappa,x,r) for x in xs]
    for i in range(len(xs)):
        if all(st[i:]): return xs[i]
    return np.nan
for r,lab in [(2.5,'tau.04'),(10/3,'tau.03')]:
    for kappa in [0.004,0.01,0.03,0.05]:
        print(lab,'kappa',kappa,'x*_ct',round(r-1,3),' '.join(f'a={a}:{boundary(a,kappa,r):.3f}' for a in [0.01,0.1,0.5,1.0,1.5,1.9]))
