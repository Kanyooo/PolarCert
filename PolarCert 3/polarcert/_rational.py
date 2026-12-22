"""Exact signed propagation adapted from the reference CPU certificates."""
from fractions import Fraction as F
from math import isqrt
import numpy as np
DIGITS=36


def exact(x):
    """Promote numpy scalars before any integer or rational operation."""
    if isinstance(x, np.integer):
        return F(int(x))
    if isinstance(x, np.floating):
        n,d = x.as_integer_ratio()
        return F(int(n),int(d))
    return F(x)


def sqrt_bounds(x, digits=DIGITS):
    x=F(x)
    if x<0: raise ValueError('negative square root')
    scale=10**digits
    z=isqrt((x.numerator*scale*scale)//x.denominator)
    lo=F(z,scale)
    return lo, lo if lo*lo==x else F(z+1,scale)


def rational_model(lam, steps):
    lam=list(map(F,lam)); n=len(lam); m=len(steps)+1
    if not n or any(x<0 for x in lam) or not steps:
        raise ValueError('A nonempty nonnegative Gram spectrum and nonempty circuit are required')
    pairs=[(i,j) for i in range(n) for j in range(i,n)]
    beta={0:lam}; H={0:[[F(s==0) for _ in pairs] for s in range(m)]}
    traj=[]; prefixes=[]; spectra=[lam]
    for s,(w,i,r,aa,bb,cc) in enumerate(steps,1):
        a,b,c=map(F,(aa,bb,cc)); bi,br=beta[i],beta[r]
        v=[a*x*x+b*y+c for x,y in zip(bi,br)]
        h=[[a*(bi[p]+bi[q])*H[i][t][k]+b*H[r][t][k]+F(t==s)
            for k,(p,q) in enumerate(pairs)] for t in range(m)]
        spectra.append(v)
        traj.append((max(map(abs,bi)),sqrt_bounds(sum(x*x for x in v))[1]))
        prefixes.append([[z*z for z in row] for row in h[:s+1]])
        beta[w],H[w]=v,h
    K2=[[h*h*(lam[p]+lam[q])/2 for h,(p,q) in zip(row,pairs)]
        for row in H[steps[-1][0]]]
    return dict(lam=lam,steps=steps,traj=traj,K2=K2,pairs=pairs,prefixes=prefixes, spectra=spectra, signed=H[steps[-1][0]])


