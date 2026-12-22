"""Exact-rational finite-error certificates for a specified rational spectrum.

All scalar polynomial operations use fractions. Square-root bounds use integer
arithmetic. SciPy only proposes positive dual weights; validity is independent
of its convergence and of floating-point rounding. Coefficients are interpreted
as the exact binary64 numbers in coefficients.py. Not an interval-in-spectrum
or GPU certificate. No eigensolver is used in a verified certificate.
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np
from certificate import robust_gain

DIGITS=36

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
    traj=[]; prefixes=[]
    for s,(w,i,r,aa,bb,cc) in enumerate(steps,1):
        a,b,c=map(F,(aa,bb,cc)); bi,br=beta[i],beta[r]
        v=[a*x*x+b*y+c for x,y in zip(bi,br)]
        h=[[a*(bi[p]+bi[q])*H[i][t][k]+b*H[r][t][k]+F(t==s)
            for k,(p,q) in enumerate(pairs)] for t in range(m)]
        traj.append((max(map(abs,bi)),sqrt_bounds(sum(x*x for x in v))[1]))
        prefixes.append([[z*z for z in row] for row in h[:s+1]])
        beta[w],H[w]=v,h
    K2=[[h*h*(lam[p]+lam[q])/2 for h,(p,q) in zip(row,pairs)]
        for row in H[steps[-1][0]]]
    return dict(lam=lam,steps=steps,traj=traj,K2=K2,pairs=pairs,prefixes=prefixes)


def verified_gain(K2, eps):
    active=[s for s,e in enumerate(eps) if e>0 and max(K2[s])>0]
    if not active: return F(0),F(0)
    nq=len(K2[0]); tiny=F(1,10**12)
    try:
        K=np.sqrt(np.array([[float(x) for x in K2[s]] for s in active]))
        es=np.array([float(eps[s]) for s in active])
        if not np.isfinite(K).all() or not np.isfinite(es).all() or np.any(es==0):
            raise ValueError('Numerical proposal outside binary64 range')
        opt=robust_gain(K,es)
        proposed=opt['p']
        if not np.isfinite(proposed).all(): raise ValueError('Invalid proposal')
        p=[max(tiny,F(float(x)).limit_denominator(10**12)) for x in proposed]
    except (ArithmeticError,ValueError):
        p=[F(1,nq)]*nq
    ps=sum(p); p=[x/ps for x in p]
    vals=[sum(x*y for x,y in zip(K2[s],p)) for s in active]
    lower=sum(eps[s]*sqrt_bounds(v)[0] for s,v in zip(active,vals))
    # Any positive weights are valid, regardless of the numerical optimizer.
    # Obtain positive rational weights even if the numerical proposal failed.
    weights=[eps[s]*sqrt_bounds(v)[1] for s,v in zip(active,vals)]
    total=sum(weights)
    w=[max(tiny,(x/total).limit_denominator(10**12)) for x in weights]
    ws=sum(w); w=[x/ws for x in w]
    upper2=max(sum(eps[s]**2*K2[s][q]/w[j] for j,s in enumerate(active))
               for q in range(len(p)))
    upper=sqrt_bounds(upper2)[1]
    return lower,upper


def verified_finite(model, promoted=(), include_underflow=True, prefix=False):
    steps,lam=model['steps'],model['lam']; n=len(lam)
    u=[F(1,2**(24 if s in promoted else 11)) for s in range(len(steps)+1)]
    eta=[F(1,2**(150 if s in promoted else 25)) if include_underflow else F(0)
         for s in range(len(steps)+1)]
    gram_norm=sqrt_bounds(sum(x*x for x in lam))[1]
    limits=[F((2-2**-23)*2**127) if s in promoted else F(65504)
            for s in range(len(steps)+1)]
    if gram_norm>limits[0]: raise ValueError('No-overflow condition unverified at Gram store')
    eps=[u[0]*gram_norm+n*eta[0]]
    quad=[F(0)]; d={0:eps[0]}
    for s,(w,i,r,aa,bb,cc) in enumerate(steps,1):
        a,b=abs(F(aa)),abs(F(bb)); M,V=model['traj'][s-1]
        q=a*d[i]**2
        if prefix:
            v=[e+z for e,z in zip(eps,quad)]+[q]
            _,pre=verified_gain(model['prefixes'][s-1],v)
        else:
            pre=a*(2*M*d[i]+d[i]**2)+b*d[r]
        if V+pre>limits[s]:
            raise ValueError(f'No-overflow condition unverified at store {s}')
        e=u[s]*(V+pre)+n*eta[s]
        quad.append(q); eps.append(e)
        if prefix:
            _,d[w]=verified_gain(model['prefixes'][s-1],[e+z for e,z in zip(eps,quad)])
        else:
            d[w]=pre+e
    low,linear=verified_gain(model['K2'],eps)
    _,finite=verified_gain(model['K2'],[e+q for e,q in zip(eps,quad)])
    norm=d[steps[-1][0]]*sqrt_bounds(max(lam))[1]
    return dict(linear_lower=low,linear_upper=linear,finite_upper=finite,
                norm_upper=norm,eps=eps,quad=quad)
