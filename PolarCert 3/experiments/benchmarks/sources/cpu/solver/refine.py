"""Refine the bounds for assignments close to the tolerance."""
from verify_gap import *
import functools
class Refined(Gain):
    def evaluate(self,lo,hi):
        g=self.archived
        active=[int(i) for i in g.active if hi[i]]
        if len(active)<2: return super().evaluate(lo,hi)
        a=g.a[active]
        b=np.array([hi[i] for i in active],float);b/=b.max()
        p=np.ones(a.shape[1])/a.shape[1]
        for _ in range(5000):
            s=np.sqrt(np.maximum(a@p,1e-270))
            der=(b/s)@a;top=der.max()
            if top<=(b@s)*(1+1.e-10):break
            p*=np.maximum(der/top,1.e-10)
            p/=p.sum()
        ps=[int(x) for x in np.rint(p*(1<<60))]
        assert sum(ps)>0 and min(ps)>=0
        proposal=b*np.sqrt(np.maximum(a@p,1.e-270))
        alpha=[max(1,int(x)) for x in np.rint((proposal/proposal.sum())*(1<<60))]
        lip=lf=0
        terms=[0]*len(ps)
        for i,ai in zip(active,alpha):
            root=math.isqrt(Q*sum(u*v for u,v in zip(self.lo[i],ps))//sum(ps))
            lip+=mul(root,lo[i]);lf+=mul(root,hi[i])
            terms=[u+c.ceiling(e*hi[i]**2,ai) for u,e in zip(terms,g.rows[i])]
        U=c.sqrt_up(c.ceiling(max(terms)*sum(alpha),Q))
        U=min(U,g(hi))
        assert lip<=lf<=U
        return lip,lf,U

@functools.lru_cache(None)
def model(name,den,d,fam):
    lam=c.spectrum(den,d,fam)
    steps=c.CIRCUITS[name][0][1]
    m=c.rational_model(lam,steps)
    return lam,steps,m,[Refined(a[:-1]) for a in m['prefixes']],Refined(m['K2'])

def check(key):
    name,den,fam,n,d,mask=key
    lam,steps,m,gains,out=model(name,den,d,fam)
    mult=n//d
    gram=sum(x*x for x in lam)*mult
    lo=budget_lo(sqrtq(gram),n,mask&1);hi=c.write_budget(c.fixed(c.sqrt_bounds(gram)[1]),n,mask&1)
    low=[lo];high=[hi];dl={0:lo};dh={0:hi}
    vals={0:lam}
    for j,(dest,i,r,aa,bb,cc) in enumerate(steps):
        vals[dest]=[F(aa)*x*x+F(bb)*y+F(cc) for x,y in zip(vals[i],vals[r])]
        vL=sqrtq(sum(x*x for x in vals[dest])*mult)
        vU=c.fixed(m['traj'][j][1]*c.sqrt_bounds(F(mult))[1])
        L,_,U=gains[j].evaluate(low,high)
        ql=mul(floorq(abs(F(aa))),mul(dl[i],dl[i]))
        qu=c.product(c.fixed(abs(F(aa))),c.product(dh[i],dh[i]))
        h=mask&(2<<j)
        el=budget_lo(vL+L+ql,n,h);eu=c.write_budget(vU+U+qu,n,h)
        assert eu is not None and el<=eu
        low.append(ql+el);high.append(qu+eu)
        dl[dest]=L+low[-1];dh[dest]=U+high[-1]
    L,_,U=out.evaluate(low,high)
    return L,U
if __name__=='__main__':
    with open(HERE/'gap_check.csv') as f:
        cases=[r for r in csv.reader(f) if r[-1]=='straddles']
    with open(HERE/'boundary_cases.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['circuit','den','family','m','d','mask','old_normalized_U','new_normalized_L','new_normalized_U','decision','new_L_times_Q','new_U_times_Q'])
        for r in cases:
            key=r[0],int(r[1]),r[2],int(r[3]),int(r[4]),int(r[5])
            L,U=check(key);t=math.isqrt(key[3])*Q
            res=(*key,int(r[8])/t,L/t,U/t,'pass' if U*100<=t else 'bound_above_tol' if L*100>t else 'straddles')
            print(res,flush=True)
            w.writerow((*res,L,U))
