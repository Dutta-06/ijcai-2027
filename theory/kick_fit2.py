# Post-hoc: fit the 3-state model (student fraction a, loop gain g) to each kick trace; print traces every 50 steps.
import re, sys, json, numpy as np
lines=[l for f in sys.argv[1:] for l in open(f) if " KICK " in l]
def sim(kappa,eps,g,a,n):
    u=v=0.0; c=1.0; cs=[]; vs=[]
    for _ in range(n):
        u=u+a*(-u+g*(v-c)); v=(1-kappa)*v+kappa*u; vs.append(v)   # v uses this step's teacher (before c update)
        c=(1-eps)*c+eps*v; cs.append(c)
    return np.array(cs),np.array(vs)
for l in sorted(lines,key=lambda l:re.search(r"KICK (\S+)",l).group(1)):
    name=re.search(r"KICK (\S+)",l).group(1); delta=float(re.search(r"delta=(\S+)",l).group(1)); pre=int(re.search(r"pre=(\d+)",l).group(1))
    c=np.array(json.loads(re.search(r" c=(\[.*?\])",l).group(1))); v=np.array(json.loads(re.search(r" v=(\[.*?\])",l).group(1)))
    b=pre//5; y=(c[b:]-c[:b].mean())/delta; yv=(v[b:]-v[:b].mean())/delta
    kappa=1-float(re.search(r"_b([\d.]+)_",name).group(1)); x=float(re.search(r"_x([\d.]+)",name).group(1)); tau=float(re.search(r"_t([\d.]+)_",name).group(1)); r=0.1/tau
    n=len(y)*5; best=(1e9,)
    for g in np.linspace(0.2,4,77):
        for a in [0.003,0.005,0.01,0.02,0.03,0.05,0.1,0.2,0.5,1.0]:
            cs,vs=sim(kappa,x*kappa,g,a,n); cb=cs.reshape(-1,5).mean(1); vb=vs.reshape(-1,5).mean(1)
            e=((cb-y)**2).sum()+((vb-yv)**2).sum()
            if e<best[0]: best=(e,g,a)
    e,g,a=best; tot=((y-y.mean())**2).sum()+((yv-yv.mean())**2).sum()
    print(f"{name:<24} r={r:.2f} fit g={g:.2f} a={a} R2={1-e/tot:.2f} -> x*_fit=g-1={g-1:.2f} (x={x}, x*_pred={r-1:.2f})")
    print("   y_c every 50 steps:", np.round(y[::10][:30],2).tolist())
