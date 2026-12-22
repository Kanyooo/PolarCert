"""Grid and dual certificates for two-block polar polynomial evaluations. Outward binary64 arithmetic.
All endpoints, including partition boundaries, denote binary rationals."""
import numpy as np
import csv,sys,math,time
from pathlib import Path
from functools import lru_cache
import coefficients
HERE=Path(__file__).resolve().parent
NAMES=['PS2-55','PS2-64','PS3-55','PS3-64']
T=257/256
DIMS=[16,64,256,420,512,1024,4096,8192,16384]
def steps(name,block=0):
    res,prog=getattr(coefficients,name.replace('-','_'))[block]
    assert res==0
    out=[]; lab={0:0}
    for t,(k,i,j,a,b,c) in enumerate(prog,1):
        out.append((lab[i],lab[j],float(a),float(b),float(c)))
        lab[k]=t
    return out
def up(x):return np.nextafter(x,np.inf)
def dn(x):return np.nextafter(x,-np.inf)
def add(x,y):return dn(x[0]+y[0]),up(x[1]+y[1])
def scale(a,x):
    l,h=x if a>=0 else x[::-1]
    return dn(a*l),up(a*h)
def mul(x,y):
    a,b=x;c,d=y
    p,q,r,s=a*c,a*d,b*c,b*d
    return (dn(np.minimum(np.minimum(p,q),np.minimum(r,s))),
            up(np.maximum(np.maximum(p,q),np.maximum(r,s))))
def mag(x):return np.maximum(-x[0],x[1])
def const(a):return a,a
def poly(x,prog):
    vs=[x]
    for i,j,a,b,c in prog:
        z=vs[i]
        if i==j:
            h=const((z[0]+z[1])*0.5)
            r=add(z,scale(-1,h))
            v=add(add(scale(a,mul(h,h)),scale(b,h)),const(c))
            v=add(v,mul(r,add(add(scale(2*a,h),const(b)),scale(a,r))))
        else:v=add(add(scale(a,mul(z,z)),scale(b,vs[j])),const(c))
        vs.append(v)
    return vs
@lru_cache(None)
def cosine(J):
    assert J>=1 and J&(J-1)==0
    if J==1:return const(np.array([1.,-1.]))
    a,b=cosine(J//2)
    lo=dn(np.sqrt(dn(dn(1+a[:-1])/2)))
    hi=up(np.sqrt(up(up(1+b[:-1])/2)))
    lo[0]=hi[0]=1.
    return np.r_[lo,0.,-hi[::-1]],np.r_[hi,0.,-lo[::-1]]
def sec(J,p):
    assert 0<=p<2*J
    return up(1./cosine(4*J)[0][p])
def nodes(lo,hi,J):
    if lo==hi:return const(np.array([lo]))
    x=add(const(lo),mul(add(const(hi),const(-lo)),scale(.5,add(const(1.),cosine(J)))))
    return np.maximum(x[0],lo),np.minimum(x[1],hi)
def gains(vs,prog,l,r,weight,stride=1):
    h=[{0:const(np.ones(len(l)))}];out=[]
    cut=np.arange(0,len(l),stride)
    for t,(i,j,a,b,c) in enumerate(prog,1):
        zz=vs[i]
        f=scale(a,add((zz[0][l],zz[1][l]),(zz[0][r],zz[1][r])))
        if i==j:f=add(f,const(b))
        kt={}
        for s in h[i].keys()|h[j].keys():
            z=mul(f,h[i][s]) if s in h[i] else None
            if i!=j and s in h[j]:
                w=scale(b,h[j][s]);z=w if z is None else add(z,w)
            kt[s]=z
        kt[t]=h[0][0];h.append(kt)
        g=np.array([mag(kt[s]) if s in kt else np.zeros(len(l)) for s in range(t+1)])
        out.append(np.maximum.reduceat(g[:-1],cut,axis=1))
    out.append(np.maximum.reduceat(up(g*weight),cut,axis=1))
    return out
def prune(L):
    piv=np.unique(L.argmax(1)); use=np.ones(L.shape[1],bool)
    for j in piv:use &= ~np.all(L<=L[:,j,None],axis=0)
    use[piv]=True
    L=L[:,use]
    if L.shape[1]>100:
        M=L/np.maximum(1e-250,L.max(1))[:,None]
        take=np.ones(L.shape[1],bool)
        for j in np.argsort(-M.sum(0))[:16]:
            if take[j]:
                take &= ~np.all(L<=L[:,j,None],axis=0)
                take[j]=True
        L=L[:,take]
    return L
def dotpos(V,Z):
    x=up(V[:,0,None]*Z[0])
    for j in range(1,V.shape[1]):x=up(x+up(V[:,j,None]*Z[j]))
    return x
def sums(V):
    z=V[:,0]
    for j in range(1,V.shape[1]):z=up(z+V[:,j])
    return z
def dual(V,L,joint):
    caps=L.max(1);w=up(V*caps);sep=sums(w)
    if not joint or L.shape[1]==1 or L.shape[0]==1:return sep
    b=np.maximum(w,1e-140)
    Z=up(L*L)
    W=up(up(V*V)/b)
    high=up(np.sqrt(up(sums(b)*dotpos(W,Z).max(1))))
    return np.minimum(sep,high)
def proposal(V,L):
    A=(L*V[:,None])**2
    w=np.zeros(A.shape[1])
    w[np.argmax(np.sqrt(A).sum(axis=0))]=1.
    for _ in range(160):
        s=np.sqrt(np.maximum(A@w,1.e-180))
        g=(1/s)@A
        a=int(np.argmax(g)); active=np.flatnonzero(w>0)
        b=active[np.argmin(g[active])]
        if g[a]<=(1+1.e-10)*sum(s) or a==b:break
        v=A@w
        d=A[:,a]-A[:,b]
        hi=w[b];lo=0.
        if np.sum(d/np.sqrt(np.maximum(v+hi*d,1e-180)))<0:
            for _ in range(45):
                mid=.5*(lo+hi)
                if np.sum(d/np.sqrt(np.maximum(v+mid*d,1e-180)))>0:lo=mid
                else:hi=mid
        w[b]-=hi;w[a]+=hi
    return np.sqrt(np.maximum(A@w,1.e-180))
basic=dual
def verified(V,L,joint):
    old=basic(V,L,joint)
    if not joint or L.shape[0]<=1 or L.shape[1]==1:return old
    assert V.shape[0]==1
    b=proposal(V[0],L)[None,:]
    assert np.all(np.isfinite(b)) and np.all(b>0)
    M=dotpos(up(up(V*V)/b),up(L*L)).max(1)
    U=up(np.sqrt(up(sums(b)*M)))
    return np.minimum(U,old)
def sup(x,d,J):return up(sec(J,2*d)*mag(x).max())
def upperlower(v,d,K):
    pivot=(v[0].min()+v[1].max())/2
    z=sup(add(v,const(-pivot)),d,K)
    return max(0.,dn(pivot-z),dn(-pivot-z)),up(abs(pivot)+z)
def spectral(prog,a,b,J=256,K=16384,pool=16):
    # a,b are enclosing singular value endpoints.
    lo=max(0.,dn(a*a));hi=up(b*b)
    x=nodes(lo,hi,K); v=poly(x,prog)
    dy=[const(np.ones(K+1))]
    for i,j,a0,b0,c in prog:
        dy.append(add(scale(2*a0,mul(v[i],dy[i])),scale(b0,dy[j])))
    d=2**len(prog)
    limits=np.array([sup(t,2**i,K) for i,t in enumerate(v)])
    L=max(sup(add(v[-1],scale(2,mul(x,dy[-1]))),d,K),limits[-1])
    z=nodes(a,b,K); y=mul(z,poly(mul(z,z),prog)[-1])
    m1,M1=upperlower(y,2*d+1,K)
    x=nodes(lo,hi,J);l,r=np.triu_indices(len(x[0]))
    w=up(np.sqrt(up(up(x[1][l]+x[1][r])/2)))
    A=gains(poly(x,prog),prog,l,r,w,stride=pool)
    deg=[2*(2**t-1) for t in range(1,len(prog)+1)]
    G=[prune(up(Ai*sec(J,p))) for Ai,p in zip(A,deg+[deg[-1]+1])]
    return prog,limits,G,L,m1,M1,b
def local(B,patterns,h,prec=1,bridge=0.):
    # All radii normalized by sqrt(m). h>=sqrt(m) on the entire class.
    prog,lim,G,L,m1,M1,b=B
    def agg(V,A):
        if prec==2:return verified(np.array(V).T,A,True)
        return dual(np.array(V).T,A,prec==1)
    high=np.array([list(s) for s in patterns])=='1'
    good=np.ones(len(patterns),bool)
    def store(t,r):
        z=up(lim[t]+r)
        good[:]&=(up(z*h)<=np.where(high[:,t],float(np.finfo('f').max),65504.))
        return np.where(good,up(up(z*np.where(high[:,t],2.**-24,2.**-11))+up(h*np.where(high[:,t],2.**-150,2.**-25))),0.)
    r=up(up(2*b*bridge)+up(h*up(bridge*bridge))) if bridge else 0.
    f=[up(r+store(0,r))];d=f.copy()
    for t,(i,j,a,b0,c) in enumerate(prog,1):
        lin=agg(f,G[t-1])
        q=up(abs(a)*up(h*up(d[i]*d[i])))
        pre=up(lin+q);e=store(t,pre)
        f.append(np.where(good,up(q+e),0.));d.append(np.where(good,up(pre+e),0.))
    out=agg(f,G[-1])
    return np.where(good,up(out+up(up(lim[-1]+up(h*d[-1]))*bridge)),np.inf)
def endpoints(band):return max(0.,dn(float(band[0]))),up(float(band[1]))
def complete(name,band,h,mask,J=256,K=16384,prec=2):
    A=spectral(steps(name),*endpoints(band),J,K,4)
    N=len(A[0])+1
    e=local(A,[mask[:N]],h,prec)[0]
    if not np.isfinite(e):return (e,)*5
    R=up(h*e)
    B=spectral(steps(name,1),A[4],A[5],J,K,4)
    direct=local(B,[mask[N:]],h,prec,e)[0]
    lo=max(0.,dn(A[4]-R));hi=up(A[5]+R)
    if hi>1.5:return e,direct,np.inf,np.inf,direct
    C=spectral(steps(name,1),lo,hi,J,K,4)
    l=local(C,[mask[N:]],h,prec)[0]
    p=up(C[3]*e)
    return e,direct,p,l,min(up(p+l),direct)
def case(band,m,mask,J=256,K=16384,prec=2):
    h=up(np.sqrt(float(m)))
    return np.array([complete(n,band,h,mask,J,K,prec) for n in NAMES])
