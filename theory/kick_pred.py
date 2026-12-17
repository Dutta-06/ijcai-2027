# Predicted response of the centre to a kick c += delta*d, reduced 2-state and 3-state discrete models.
import numpy as np
def sim(kappa,x,r,a=None,n=3000):
    eps=x*kappa; u=v=0.0; c=1.0; ys=[]
    for t in range(n):
        if a is None: u=r*(v-c)            # quasi-steady student
        else: u=u+a*(-u+r*(v-c))
        vn=(1-kappa)*v+kappa*u; cn=(1-eps)*c+eps*v; v,c=vn,cn; ys.append(c)
    return np.array(ys)
def eig(kappa,x,r):
    T=kappa*((r-1)-x); D=kappa**2*x; disc=T*T-4*D
    if disc<0: return -T/2, np.sqrt(-disc)/2
    return -(T+np.sqrt(disc))/2, 0.0   # slowest decay
for kappa,r,xs in [(0.01,2.5,[2,2.5,3,4,6]),(0.01,10/6,[1.0,2.0]),(0.004,2.5,[2.5,4])]:
    for x in xs:
        s,w=eig(kappa,x,r); y=sim(kappa,x,r); y1=sim(kappa,x,r,a=0.1)
        zc=np.argmax(y<0) if (y<0).any() else -1; zc1=np.argmax(y1<0) if (y1<0).any() else -1
        print(f"kappa={kappa} tau_t={0.1/r:.3f} x={x}: sigma/kappa={s/kappa:.3f} omega/kappa={w/kappa:.3f} "
              f"first zero step={zc} (a=.1:{zc1}) min={y.min():.3f} (a=.1:{y1.min():.3f}) 1/e step={np.argmax(np.abs(y)<np.exp(-1)) }")
