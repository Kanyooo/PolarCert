"""Enclose the solver gap using feasible rational weights and outward bounds."""

import csv, math, sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
HERE=Path(__file__).resolve().parent
GRID=HERE.parents[1]/'grid'/'configs'
sys.path.insert(0,str(GRID))
import config_sweep as c
Q=c.UNIT
def floorq(x):return F(x)*Q//1
def sqrtq(x):return math.isqrt(F(x)*Q**2//1)
def budget_lo(nrm,n,high):
    return (nrm>>(24 if high else 11)) + ((n*Q)>>(150 if high else 25))
def mul(a,b):return a*b//Q

class Gain:
    def __init__(self,A):
        self.archived=c.Gain(A)
        self.lo=[[floorq(x) for x in row] for row in A]
    def evaluate(self,low,high):
        g=self.archived
        U=g(high)
        active=[int(i) for i in g.active if high[i]]
        if not active:
            assert U==0
            return 0,0,0
        if len(active)==1:
            p=np.zeros(g.a.shape[1]);p[g.a[active[0]].argmax()]=1
        else:
            a=g.a[active]
            bs=np.array([high[i] for i in active],float)
            bs/=np.max(bs)
            p=np.ones(a.shape[1])/a.shape[1]
            for _ in range(40):
                s=np.sqrt(np.maximum(a@p,1e-280))
                der=(bs/s)@a
                if np.max(der)<=1.00001*np.sum(bs*s):break
                p*=np.maximum(der/np.max(der),1e-10)
                p/=np.sum(p)
        # Nonnegative rational simplex point p/sum(p), by integer construction.
        v=[int(x) for x in np.rint(p*(1<<56))]
        pairs=[(j,pj) for j,pj in enumerate(v) if pj]
        denom=sum(v)
        assert min(v)>=0 and denom>0
        L=Lfixed=0
        for i in active:
            z=sum(self.lo[i][j]*pj for j,pj in pairs)
            r=math.isqrt(z*Q//denom)
            L+=mul(low[i],r)
            Lfixed+=mul(high[i],r)
        assert 0<=L<=Lfixed<=U
        return L,Lfixed,U

def iter_grid(group):
    name,den,d,fam=group
    lam=c.spectrum(den,d,fam)
    steps=c.CIRCUITS[name][0][1]
    model=c.rational_model(lam,steps)
    stages=[Gain(a[:-1]) for a in model['prefixes']]
    output=Gain(model['K2'])
    for n in [16,256,4096,16384]:
        mult=n//d
        gram0=sum(x*x for x in lam)*mult
        gram=sqrtq(gram0),c.fixed(c.sqrt_bounds(gram0)[1])
        vals={0:lam}
        state={}
        for first in (0,1):
            lo=budget_lo(gram[0],n,first);hi=c.write_budget(gram[1],n,first)
            state[first]=([lo],[hi],{0:lo},{0:hi},0.)
        for t,(dest,i,r,aa,bb,cc) in enumerate(steps,1):
            updated={}
            vals[dest]=[F(aa)*x*x+F(bb)*y+F(cc) for x,y in zip(vals[i],vals[r])]
            vL=sqrtq(sum(x*x for x in vals[dest])*mult)
            vU=c.fixed(model['traj'][t-1][1]*c.sqrt_bounds(F(mult))[1])
            assert vL<=vU
            for mask,(low,high,dl,dh,worst) in state.items():
                L,Lfixed,U=stages[t-1].evaluate(low,high)
                worst=max(worst,(U-Lfixed)/U if U else 0)
                ql=mul(floorq(abs(F(aa))),mul(dl[i],dl[i]))
                qu=c.product(c.fixed(abs(F(aa))),c.product(dh[i],dh[i]))
                rl=L+ql;ru=U+qu
                for h in (0,1):
                    el=budget_lo(vL+rl,n,h);eu=c.write_budget(vU+ru,n,h)
                    if eu is None: continue
                    assert el<=eu
                    updated[mask|(h<<t)]=(low+[ql+el],high+[qu+eu],{**dl,dest:rl+el},{**dh,dest:ru+eu},worst)
            state=updated
        for mask,(low,high,dl,dh,worst) in state.items():
            L,Lfixed,U=output.evaluate(low,high)
            yield (name,den,fam,n,d,mask),L,Lfixed,U,worst

def run():
    with open(GRID/'config_bounds.csv') as fd:
        ref={(r[0],int(r[1]),r[2],int(r[3]),int(r[4]),int(r[5])):(int(r[9]) if r[9] else None) for r in list(csv.reader(fd))[1:]}
    todo={k for k in ref if ref[k] is not None}
    groups=sorted({(name,den,d,fam) for name,den,fam,n,d,m in ref})
    stats=[]
    with open(HERE/'gap_check.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['circuit','endpoint_denominator','family','m','d','mask','recursion_L_times_Q','fixed_budget_L_times_Q','archived_U_times_Q','fixed_relative_gap','recursion_relative_gap','largest_prefix_fixed_gap','decision'])
        for g in groups:
            for key,L,Lfixed,U,worst in iter_grid(g):
                assert U==ref[key] and U>0
                todo.remove(key)
                tol=Q*math.isqrt(key[3])
                decision='pass' if U*100<=tol else ('bound_above_tol' if L*100>tol else 'straddles')
                stats.append(((U-Lfixed)/U,(U-L)/U,worst,decision))
                writer.writerow([*key,L,Lfixed,U,*stats[-1]])
    assert not todo
    from collections import Counter
    print('layouts',len(ref),'finite',len(stats),'excluded overflow check',sum(v is None for v in ref.values()),Counter(r[-1] for r in stats))
    print('rows p50 p95 p99 max; columns fixed, full recurrence, worst prefix')
    print(np.quantile(np.asarray([s[:3] for s in stats]),[.5,.95,.99,1],axis=0))
if __name__=='__main__':run()
