"""Comparison kernels. Each row is one bounded source, each column one spectral channel."""
import os
for k in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','RAYON_NUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import sys,time,math,csv,statistics,json,resource,platform,gc,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
import numpy as np
import scipy,scipy.sparse as sp
import clarabel as cl
import psutil
DIR=D/'data'
OUT=D/'raw'
DIR.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
METHODS=['original','blocks','socp','mw','exchange']
NAMES=['PS3-64','PS2-55','PS2-64','PS3-55']
CASES=[(x,b) for b in ['uniform16','cluster32'] for x in NAMES]
def path(n,name,mode):return DIR/f'{n}_{name}_{mode}.npy'

def up(x):return np.nextafter(x,math.inf)
def down(x):return np.nextafter(x,-math.inf)
def enclose(x):
    a=np.array(x,dtype=float)
    return down(a),up(a)
def add(a,b):return down(a[0]+b[0]),up(a[1]+b[1])
def mul(a,b):
    ac,ad,bc,bd=a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]
    return down(np.minimum(np.minimum(ac,ad),np.minimum(bc,bd))),up(np.maximum(np.maximum(ac,ad),np.maximum(bc,bd)))
def generate(n,name,mode,den=16):
    # Outward coefficient intervals. For this benchmark, the nominal first-order
    # budgets are fixed, with no contribution from quadratic perturbations.
    sys.path.insert(0,str(D.parents[1]/'grid'/'configs'))
    import config_sweep as c
    from fractions import Fraction as F
    fam='uniform' if mode=='uniform16' else 'endpoint_cluster'
    lam=c.spectrum(den,n,fam);steps=c.CIRCUITS[name][0][1]
    S=len(steps)+1
    idx={0:0};vals=[lam];adj=[]
    I,J=np.triu_indices(n)
    for t,(dst,left,right,aa,bb,cc) in enumerate(steps,1):
        a,b,e=map(F,(aa,bb,cc));i,j=idx[left],idx[right]
        lo,hi=enclose([a*x for x in vals[i]])
        coeff=(down(lo[I]+lo[J]),up(hi[I]+hi[J]))
        adj.append((i,j,coeff,(float(b),float(b))))
        vals.append([a*x*x+b*y+e for x,y in zip(vals[i],vals[j])])
        idx[dst]=t
    H=[(0.,0.)]*(S-1)+[(1.,1.)]
    for t in range(S-1,0,-1):
        i,j,a,b=adj[t-1]
        H[i]=add(H[i],mul(H[t],a));H[j]=add(H[j],mul(H[t],b))
    v=[]
    for t,values in enumerate(vals):
        high=(mode=='cluster32' and t==0)
        v.append(c.sqrt_bounds(sum(x*x for x in values))[1]/(1<<(24 if high else 11))+F(n,1<<(150 if high else 25)))
    lo,hi=enclose(lam)
    w=(down((lo[I]+lo[J])*.5),up((hi[I]+hi[J])*.5))
    z=np.empty((4,S,len(I)))
    for s in range(S):
        h=mul(H[s],enclose(v[s]))
        x,y=mul(mul(h,h),w)
        z[0,s]=np.maximum(0,x);z[1,s]=y;z[2,s]=(z[0,s]+z[1,s])/2
        z[3,s]=np.sign(h[0]+h[1])*np.sqrt(z[2,s])
    assert np.isfinite(z).all() and np.all(z[1]>=z[0]) and z[1].max()<1.e20
    assert all(z[0].max(axis=1)>1e-40)
    if n<=16:
        model=c.rational_model(lam,steps)
        for s,row in enumerate(model['K2']):
            for q,k in enumerate(row):
                assert F(float(z[0,s,q]))<=k*v[s]**2<=F(float(z[1,s,q]))
    return z

# Common positive-dot enclosures. Unit roundoff < eps, allow a factor larger
# than gamma_(2m+4) on a nonnegative m-term dot even without pairwise summation.
def check(z,p,alpha):
    L2,U2,H,A=z;S,Q=H.shape
    p=np.maximum(np.asarray(p),0.0)
    p=p/max(float(p.max()),1.e-300)
    p[p<1.e-50]=0.
    if not p.any():p[:]=1
    ep=np.finfo(float).eps
    f=4.*(Q+4)*ep
    g=4.*(S+4)*ep
    # Positive products. For lower endpoints a subnormal can only affect the
    # result by at most Q*tiny; discard more than this before taking sqrt.
    dl=(L2@p)*(1.-f)-1.e-245
    low=math.fsum(float(x) for x in np.sqrt(np.maximum(dl,0.)/(p.sum()*(1.+f))))*(1.-g)
    def ub(a):
        a=np.maximum(a/np.max(a),1.e-45)
        return math.sqrt(float(np.max((1./a)@U2))*float(a.sum()))*(1.+g)
    upper=ub(np.sqrt(np.maximum(H@p,1.e-160)))
    if alpha is not None and np.max(alpha)>0.:
        upper=min(upper,ub(alpha))
    gap=(upper-low)/upper
    assert 0<=gap<=1 and math.isfinite(gap),(low,upper,gap)
    return low,upper,gap

def spectral(z,tol,kind):
    H=z[2];S,Q=H.shape
    # Original multiplicative update (same uniform initialization), or an
    # exchange solver for the same concave simplex program.
    if kind=='mw':
        p=np.full(Q,1./Q)
        for it in range(1,5001):
            s=np.sqrt(np.maximum(H@p,1.e-200));grad=(1./s)@H
            top=grad.max()
            if top<=s.sum()*(1.+1.95*tol) or it==5000:break
            p*=np.maximum(grad/top,1.e-10)
            p/=p.sum()
        return p,s,it,'converged' if it<5000 else 'iteration_limit'
    p=np.zeros(Q)
    p[int(np.argmax(np.sqrt(H).sum(axis=0)))]=1.
    for it in range(1,501):
        value=H@p;s=np.sqrt(np.maximum(value,1.e-190))
        grad=(1./s)@H
        a=int(np.argmax(grad))
        if grad[a]<=s.sum()*(1.+1.95*tol) or it==500:break
        ids=np.flatnonzero(p);b=int(ids[np.argmin(grad[ids])])
        if a==b:break
        diff=H[:,a]-H[:,b];end=p[b]
        if diff@(1./np.sqrt(np.maximum(value+end*diff,1.e-190)))>=0:step=end
        else:
            l=0.;r=end;step=0.
            for _ in range(40):
                root=np.sqrt(np.maximum(value+step*diff,1.e-190))
                terms=diff/root
                f=float(terms.sum())
                if abs(f)<=s.sum()*1.e-10:break
                if f>0:l=step
                else:r=step
                y=step+2*f/np.sum(terms*terms/root)
                step=y if l<y<r else (l+r)*.5
                if r-l<=1.e-15:break
        p[b]-=step;p[a]+=step
    return p,s,it,'converged' if it<500 else 'iteration_limit'

def pack(z,kind):
    H,A=z[2:];S,Q=H.shape
    r=np.sqrt(np.max(H,axis=1));rho=r/r.sum()
    B=A/r[:,None];t=S+1
    if kind in ['original','blocks']:
        # JKN (3.2): diagonal (mu, x_1,...,x_S), off-diagonal sqrt(rho_s)*B_sq/2.
        # Duplicated diagonals share variables. Clarabel uses upper svec, sqrt(2) scaling.
        if kind=='original':
            N=t*Q;R=N*(N+1)//2;cones=[cl.PSDTriangleConeT(N)]
            j=np.arange(N,dtype=np.int64).reshape(t,Q)
            diag=j*(j+3)//2;off=j[1:]*(j[1:]+1)//2+j[0]
        else:
            K=t*(t+1)//2;R=Q*K
            cones=[cl.PSDTriangleConeT(t) for _ in range(Q)]
            j=np.arange(t,dtype=np.int64)[:,None]
            shift=K*np.arange(Q,dtype=np.int64)
            diag=j*(j+3)//2+shift;off=j[1:]*(j[1:]+1)//2+shift
        b=np.zeros(R)
        b[off]=np.sqrt(rho[:,None]*.5)*B
        C=sp.csc_matrix((-np.ones(t*Q),diag.ravel(),np.arange(t+1)*Q),shape=(R,t))
        cost=np.r_[1.,rho]
        pindex=diag[0]
    else:
        # Exact SOCP reduction: x_s*y_s >= 1/4, mu >= sum_s rho B^2 y_s.
        cost=np.r_[1.,rho,np.zeros(S)]
        r0=np.arange(S)*3+Q
        rr=np.r_[np.arange(Q),r0,r0+1,r0,r0+1,np.tile(np.arange(Q),S)]
        cc=np.r_[np.zeros(Q,dtype=int),np.tile(np.arange(1,t),2),np.tile(np.arange(t,t+S),2),np.repeat(np.arange(t,t+S),Q)]
        vv=np.r_[-np.ones(Q+3*S),np.ones(S),(rho[:,None]*B*B).ravel()]
        C=sp.csc_matrix((vv,(rr,cc)),shape=(Q+3*S,1+2*S))
        b=np.zeros(Q+3*S);b[r0+2]=1
        cones=[cl.NonnegativeConeT(Q)]+[cl.SecondOrderConeT(3) for _ in range(S)]
        pindex=slice(0,Q)
    return cost,C,b,cones,pindex,rho

def conic(z,kind,accuracy):
    cost,C,b,cones,idx,rho=pack(z,kind)
    st=cl.DefaultSettings()
    st.verbose=False;st.max_threads=1;st.max_iter=100
    st.tol_gap_abs=st.tol_gap_rel=st.tol_feas=accuracy
    solver=cl.DefaultSolver(sp.csc_matrix((len(cost),len(cost))),cost,C,b,cones,st)
    ans=solver.solve()
    p=np.asarray(ans.z)[idx]
    alpha=np.asarray(ans.x)[1:len(rho)+1]*rho
    return p,alpha,ans.iterations,str(ans.status)

def compute(z,kind,tol=1e-6):
    tic=time.perf_counter_ns();cpu=time.process_time_ns()
    for retry in range(3):
        if kind in ('mw','exchange'):
            p,a,it,status=spectral(z,tol*(.1**retry),kind)
        else:
            p,a,it,status=conic(z,kind,tol*(.1**(1+2*retry)))
        before=time.perf_counter_ns()
        L,U,gap=check(z,p,a)
        if gap<=tol or status=='iteration_limit':break
    end=time.perf_counter_ns()
    return dict(wall_ms=(end-tic)*1.e-6,cpu_ms=(time.process_time_ns()-cpu)*1.e-6,
                final_check_ms=(end-before)*1.e-6,lower=L,upper=U,gap=gap,
                iterations=it,status=status,retries=retry,passed=int(gap<=tol))

if __name__=='__main__':
    for n in [4,8,16,32,64]:
        z=generate(n,'PS3-64','uniform16')
        for m in ['mw','exchange','socp','blocks']+(['original'] if n<=8 else []):
            r=compute(z,m)
            print(n,m,round(r['wall_ms'],3),r['gap'],r['status'],r['iterations'],r['retries'],resource.getrusage(0).ru_maxrss//2**20,flush=True)
