import re,sys,collections
L=open(sys.argv[1]).read().splitlines()
pat=re.compile(r'\[gpu\d\] (\S+) ep(\d+) loss=(\S+) Hind=(\S+) Hmean=(\S+) nproto=(\d+) top=(\S+)(?: uniqW=(\d+))?')
T=collections.defaultdict(list)
for l in L:
    m=pat.search(l)
    if m: n,e,lo,hi,hm,np_,top,u=m.groups(); T[n].append((int(e),float(hi),float(hm),int(np_),float(top),int(u) if u else None))
for n in sorted(T):
    t=T[n]; esc=next((e for e,hi,*_ in t if hi<0.9),None)
    u=[x[5] for x in t]
    print(f"{n:<24} ep{t[-1][0]:>3} esc={esc}  uniqW first/min/last={u[0]}/{min(x for x in u if x is not None)}/{u[-1]}  nproto traj={[x[3] for x in t][::4]}")
