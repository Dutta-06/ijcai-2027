import re, sys, json, numpy as np
lines=[l for f in sys.argv[1:] for l in open(f) if " KICK " in l]
pred={}
def eig(kappa,x,r):
    T=kappa*((r-1)-x); D=kappa**2*x; disc=T*T-4*D
    return (-T/2, np.sqrt(-disc)/2) if disc<0 else (-(T+np.sqrt(disc))/2,0.0)
out={}
for l in lines:
    name=re.search(r"KICK (\S+)",l).group(1); delta=float(re.search(r"delta=(\S+)",l).group(1)); pre=int(re.search(r"pre=(\d+)",l).group(1))
    c=np.array(json.loads(re.search(r" c=(\[.*?\])",l).group(1))); v=np.array(json.loads(re.search(r" v=(\[.*?\])",l).group(1)))
    b=pre//5; base=c[:b].mean(); y=(c[b:]-base)/delta; t=np.arange(len(y))*5+2.5
    vb=v[:b].mean(); yv=(v[b:]-vb)/delta
    kappa=1-float(re.search(r"_b([\d.]+)_",name).group(1)); tau=float(re.search(r"_t([\d.]+)_",name).group(1)); x=float(re.search(r"_x([\d.]+)",name).group(1)); r=0.1/tau
    best=(1e9,)
    for sg in np.linspace(0,0.05,501):
        for om in np.linspace(0,0.05,251):
            M=np.stack([np.exp(-sg*t)*np.cos(om*t),np.exp(-sg*t)*np.sin(om*t)],1)
            co,res,_,_=np.linalg.lstsq(M,y,rcond=None); e=((M@co-y)**2).sum()
            if e<best[0]: best=(e,sg,om,co)
    e,sg,om,co=best; sp,wp=eig(kappa,x,r)
    zc=int(t[np.argmax(y<0)]) if (y<0).any() else -1; mi=y.min(); tmin=int(t[np.argmin(y)])
    noise=c[:b].std()/delta; r2=1-e/((y-y.mean())**2).sum()
    out[name]=dict(kappa=kappa,x=x,tau=tau,sig=sg,om=om,sp=sp,wp=wp)
    print(f"{name:<24} sig/k={sg/kappa:5.2f} (pred {sp/kappa:4.2f})  om/k={om/kappa:5.2f} (pred {wp/kappa:4.2f})  R2={r2:.2f}  "
          f"zero@{zc} min={mi:.2f}@{tmin}  prenoise={noise:.3f}  y[0..4]={np.round(y[:5],2)}  vmin={yv.min():.2f}")
json.dump(out,open("kick_fit.json","w"))
