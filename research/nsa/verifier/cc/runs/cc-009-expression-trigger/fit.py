"""Carry expression along the curve: ridge from 12 curve values to the change of 52 blendshapes, trained on
12 clips (ridge strength by leave-one-clip-out there), tested on 6 others.
usage: python -I fit.py DIR_WITH_NPZ/"""
import sys

import numpy as np

D = sys.argv[1]
TR=[f"old{k}" for k in range(8)]+["52","53","54","55"]; TE=["56","58","59","60","61","64"]
L=lambda c: np.load(D+c+".npz")
names={"brow":range(1,6),"lid/eye":range(9,23),"mouth/jaw":range(23,50)}
def pairs(c,cols,maxd):
    z=L(c); f=z["f"]; r,i=f[:,1].astype(int),f[:,2].astype(int); k=(i>r)&(i-r<maxd); return f[k][:,cols],z["my"][r[k]],z["mp"][r[k]],z["mp"][i[k]]
SRC={"decoder MV":slice(3,15),"codec + LK6":slice(27,39),"true landmarks":slice(15,27)}
for R in (4,8):
    print(f"== stride {R}, frames between inferences only")
    for s,cols in SRC.items():
        X=np.concatenate([pairs(c,cols,R)[0] for c in TR]); Y=np.concatenate([(lambda q:q[3]-q[2])(pairs(c,cols,R)) for c in TR])
        # ridge strength by leave-one-clip-out on the training clips only
        best=None
        for lam in (1e-4,1e-3,1e-2,1e-1,1,10):
            e=[]
            for c in TR:
                o=[t for t in TR if t!=c]; Xo=np.concatenate([pairs(t,cols,R)[0] for t in o]); Yo=np.concatenate([(lambda q:q[3]-q[2])(pairs(t,cols,R)) for t in o])
                W=np.linalg.solve(Xo.T@Xo+lam*np.eye(12),Xo.T@Yo); x,m,_,y=pairs(c,cols,R); e.append(np.abs(np.clip(m+x@W,0,1)-y).max(1).mean())
            if best is None or np.mean(e)<best[0]: best=(np.mean(e),lam)
        W=np.linalg.solve(X.T@X+best[1]*np.eye(12),X.T@Y)
        H,G,per=[],[],[]
        for c in TE:
            x,m,_,y=pairs(c,cols,R); h,p=np.abs(m-y),np.abs(np.clip(m+x@W,0,1)-y); H.append(h);G.append(p); per.append((h.max(1).mean(),p.max(1).mean()))
        H,G=np.concatenate(H),np.concatenate(G)
        print(f" {s:15} lam {best[1]:g} | worst channel per frame: mean {H.max(1).mean():.4f} -> {G.max(1).mean():.4f}, p95 {np.quantile(H.max(1),.95):.3f} -> {np.quantile(G.max(1),.95):.3f} | "+", ".join(f"{n} {H[:,list(v)].mean():.4f}->{G[:,list(v)].mean():.4f}" for n,v in names.items())+f" | clips improved {sum(b<a for a,b in per)}/6")
