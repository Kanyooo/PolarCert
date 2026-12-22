"""Verify a rank-two witness for a full two-block scheme. Integer outward intervals."""
import math
from fractions import Fraction
from . import coefficients as cf
names=['PS2_55','PS2_64','PS3_55','PS3_64']
Q=1<<320
class I:
    def __init__(self,l,u=None):
        if u is None:
            a,b=l.as_integer_ratio()
            assert Q%b==0
            self.l=self.u=a*(Q//b)
        else:self.l,self.u=l,u
    def __add__(x,y):return I(x.l+y.l,x.u+y.u)
    def __mul__(x,y):
        p=x.l*y.l,x.l*y.u,x.u*y.l,x.u*y.u
        return I(min(p)//Q,-((-max(p))//Q))
    def lo(x):return max(x.l,-x.u,0)
    def hi(x):return max(-x.l,x.u)
def mul(X,Y):
    a,b,c,d,e=X;f,g,h,j,k=Y
    return a*f+b*h,a*g+b*j,c*f+d*h,c*g+d*j,e*k
def verify(r):
    m=r['m']; assert type(m)==int and 16<=m<=256
    assert Fraction(r["lower"])>=0 and Fraction(r["upper"])<=1
    name=r['scheme'];assert name in names
    z=I(0)
    x,y,b=[I(float.fromhex(t)) for t in r['input']]
    assert all(t.l>0 and Fraction(t.l,Q)>=Fraction(r['lower']) and Fraction(t.u,Q)<=Fraction(r['upper']) for t in [x,y,b])
    inp=x,z,z,y,b
    err={int(k):[I(float.fromhex(t)) for t in q] for k,q in r['errors'].items()}
    assert all(0<=k<12 for k in err)
    def replay(inj):
        X=inp
        t=0
        def store(G):
            nonlocal t
            assert max(x.hi() for x in G)<=65504*Q
            if t in inj:
                a,d,f=inj[t]
                z2=sum(e.lo()**2 for e in G[:4])+(m-2)*G[-1].lo()**2
                b2=a.hi()**2+d.hi()**2+2*f.hi()**2
                nu=m*(Q>>25) if r['subnormal'] else 0
                # ceil sqrt(b2) <= 2^-11 sqrt(z2)+nu
                assert (max(0,math.isqrt(b2-1)+1-nu)<<11)**2<=z2
                G=tuple(p+q for p,q in zip(G,[a,f,f,d,z]))
            assert max(x.hi() for x in G)<=65504*Q
            t+=1
            return G
        for res,steps in getattr(cf,name):
            assert not res
            a,b,c,d,e=X
            B={0:store(mul(X,(a,c,b,d,e)))}
            for k,i,j,a,b,d in steps:
                B[k]=store(tuple(I(a)*v+I(b)*w+e for v,w,e in zip(mul(B[i],B[i]),B[j],(I(d),z,z,I(d),I(d)))))
            X=mul(B[k],X)
        assert t==12
        return X
    S,T=replay(err),replay({})
    v=sum((a+I(-1)*b).lo()**2 for a,b in zip(S[:4],T[:4]))
    assert 10000*v>m*Q*Q
    return math.isqrt((v*10**24)//(m*Q*Q))
