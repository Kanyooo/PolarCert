"""Coarse upper bounds for ranking all 4096 layouts before refinement."""
from ._grid import endpoints, spectral, steps, local, up, dn
import numpy as np
from functools import lru_cache
from itertools import product
@lru_cache(None)
def pat(n):return [''.join(b) for b in product('01',repeat=n)]
def quick(band,name,h,J=128):
    a,b=endpoints(band)
    A=spectral(steps(name),a,b,J)
    n=len(A[0])+1; delta=local(A,pat(n),h)
    suffix=pat(12-n)
    res=np.full((len(delta),len(suffix)),np.inf)
    B=spectral(steps(name,1),A[4],A[5],J)
    for i,e in enumerate(delta):
        if e<=.015:res[i,:]=local(B,suffix,h,bridge=e)
    bins=[0.,.0001,.0005,.002,.005,.01,.02,.05,.1,.25,.5,1.]
    for p,q in zip(bins,bins[1:]):
        k=np.flatnonzero((h*delta>p)&(h*delta<=q))
        if not k.size:continue
        dx=up(h*delta[k].max());low=max(0,dn(A[4]-dx));high=up(A[5]+dx)
        if high>1.15:continue
        C=spectral(steps(name,1),low,high,J)
        loc=local(C,suffix,h)
        res[k,:]=np.minimum(res[k,:],up(loc[None,:]+up(C[3]*delta[k,None])))
    return res.ravel()
