"""Verify a rank-two witness for a full two-block scheme. Integer outward intervals."""
import sys,math,json,csv,itertools
from fractions import Fraction
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
import coefficients as cf
bands=[(a,'1') for a in ['0.9','0.75','0.5','0.25','0.1','0.01','0.001','0']]+[('0.25','0.5'),('0.5','0.75'),('0.25','0.75'),('0.125','0.5'),('0.125','0.25'),('0.0625','0.125')]
dims=(16,256,16384)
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
def supports(r):return sum(1<<int(k) for k in r['errors'])
def surviving(rows):
    e={supports(r) for r in rows}
    return [k for k in range(4096) if all(h&k for h in e)]

if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions must be enabled')
    rows=json.loads((ROOT/'original.json').read_text())
    for r in rows:
        assert not r['subnormal'] and verify(r)==r['floor_e12']
        print(r['scheme'],r['m'],tuple(r['errors']),r['floor_e12']/1.e12)
    left=surviving(rows)
    assert min(k.bit_count() for k in left)==11
    assert int('111111111101'[::-1],2) in left
    print('For max_m >= 256, the common mask needs at least 11 FP32 stores.')
