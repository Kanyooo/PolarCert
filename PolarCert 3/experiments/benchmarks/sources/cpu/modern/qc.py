"""Propose quadratic multipliers with SLSQP and verify them in exact arithmetic."""

from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from functools import lru_cache
import sys,math,time,csv,json
import numpy as np
from scipy.optimize import minimize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
GRID=ROOT.parent/'grid'/'configs'
sys.path.insert(0,str(GRID))
import config_sweep as c
Q=c.UNIT

def load(path):
    with open(path) as f:
        return {(r[0],int(r[1]),r[2],int(r[3]),int(r[4]),int(r[5])):r for r in list(csv.reader(f))[1:]}
def inputs(separate=False):
    base=load(GRID/'config_bounds.csv')
    refin=load(ROOT/'solver'/'boundary_cases.csv')
    ok={k for k,r in base.items() if r[-1] and 100*int(r[-1])<=math.isqrt(k[3])*Q}
    ok.update(k for k,r in refin.items() if r[9]=='pass')
    neg=defaultdict(set)
    for k,r in load(ROOT/'paired_bounds.csv').items():
        if r[7]=='excluded':neg[k[:-1]].add(k[-1])
    bad={k for k in base if any(k[-1]&m==k[-1] for m in neg[k[:-1]])}
    assert len(ok)==2264 and len(bad)==11145 and not (ok&bad)
    if separate:
        rows=load(ROOT/'baselines'/'bounds.csv')
        assert base.keys()==rows.keys()
        base={k:[r[9]] for k,r in rows.items()}
        ok={k for k,r in base.items() if r[-1] and 100*int(r[-1])<=math.isqrt(k[3])*Q}
        assert len(ok)==2101 and not(ok&bad)
    return base,ok,bad

@lru_cache(None)
def build(name,den,fam,d):
    lam=c.spectrum(den,d,fam)
    steps=c.CIRCUITS[name][0][1]
    m=c.rational_model(lam,steps)
    pairs=m['pairs']; S=len(steps)+1
    H={0:[[F(j==0) for j in range(S)] for p in pairs]}
    vals={0:lam};parents=[]
    for t,(dest,i,r,aa,bb,cc) in enumerate(steps,1):
        a,b,e=map(F,(aa,bb,cc))
        parents.append(H[i])
        h=[[a*(vals[i][u]+vals[i][v])*x+b*y+int(j==t) for j,(x,y) in enumerate(zip(H[i][k],H[r][k]))] for k,(u,v) in enumerate(pairs)]
        vals[dest]=[a*x*x+b*y+e for x,y in zip(vals[i],vals[r])]
        H[dest]=h
    weights=[(lam[u]+lam[v])/2 for u,v in pairs]
    assert all(x*x*w==m['K2'][j][k] for k,(row,w) in enumerate(zip(h,weights)) for j,x in enumerate(row))
    return lam,steps,m,[c.Gain(z[:-1]) for z in m['prefixes']],c.Gain(m['K2']),h,weights,parents

def problem(key,archived,separate=False):
    name,den,fam,n,d,mask=key
    lam,steps,m,stages,out,h,w,parents=build(name,den,fam,d)
    mult=n//d
    gram=c.fixed(c.sqrt_bounds(sum(x*x for x in lam)*mult)[1])
    v=[c.write_budget(gram,n,mask&1)];rad={0:v[0]};ds=[];rho=[]
    for j,(dest,i,r,aa,bb,cc) in enumerate(steps):
        ds.append(rad[i])
        z=c.product(c.fixed(abs(F(aa))),c.product(rad[i],rad[i]))
        linear=sum(c.product(x,y) for x,y in zip(v,stages[j].row_max)) if separate else stages[j](v)
        pre=linear+z
        V=c.fixed(m['traj'][j][1]*c.sqrt_bounds(F(mult))[1])
        eps=c.write_budget(V+pre,n,mask&(2<<j))
        assert eps is not None
        v.append(z+eps);rho.append(1-F(eps,z+eps)**2)
        rad[dest]=pre+eps
    assert (sum(c.product(x,y) for x,y in zip(v,out.row_max)) if separate else out(v))==archived
    # h and g are signed; the final nonnegative weights w avoid irrational square roots.
    H=[[x*F(b,archived) for x,b in zip(row,v)] for row in h]
    G=[[[x*F(b,r) for x,b in zip(row,v)] for row in ht] for r,ht in zip(ds,parents)]
    return H,w,G,rho

def propose(prob):
    H,w,G,rho=prob
    a=np.array(H,float)*np.sqrt(np.array(w,float))[:,None]
    g=np.asarray(G,float)
    rho=np.array(rho,float)
    S=a.shape[1]
    # Drop the first dependent inequality: D0/d0 = x0, so it is redundant.
    g=g[1:];rho=rho[1:]
    z=g.transpose(1,0,2)
    C=a[:,:,None]*a[:,None,:]
    M=z[:,:,:,None]*z[:,:,None,:]
    Mm=M.reshape(len(z),S-2,-1).transpose(0,2,1).copy()
    vals=np.max(abs(a),axis=0)
    init=np.r_[np.maximum(vals*vals.sum()*1.01,1.e-10),np.zeros(S-2)]
    obj=np.r_[np.ones(S),-rho]
    # variables l_0,...,l_{S-1}, p_2,...,p_{S-1}. theta_t=rho_t*p_t.
    A=np.c_[np.eye(S)[2:],-np.eye(S-2)]
    memo={}
    def evals(x):
        if 'x' not in memo or not np.array_equal(memo['x'],x):
            D=np.diag(x[:S])-C-(Mm@(x[S:]*rho)).reshape(C.shape)
            eig,V=np.linalg.eigh(D)
            u=V[:,:,0]
            J=np.c_[u**2,-rho*((z@u[:,:,None])[:,:,0])**2]
            memo.update(x=x.copy(),e=eig[:,0],jac=J)
        return memo['e'],memo['jac']
    res=minimize(lambda x:obj@x,init,jac=lambda x:obj,method='SLSQP',
        constraints=[dict(type='ineq',fun=lambda x:A@x,jac=lambda x:A),
                     dict(type='ineq',fun=lambda x:evals(x)[0],jac=lambda x:evals(x)[1])],
        bounds=[(0,None)]*len(init),options={'maxiter':65,'ftol':1e-10})
    x=np.maximum(res.x,0)
    x[S:]=np.minimum(x[S:],x[2:S])
    x[:S]+=max(0,-min(evals(x)[0]))+1e-9
    return x, np.sqrt(obj@x),res.success

def pos(A):
    # All leading principal minors positive, fraction-free elimination.
    n=len(A);p=1
    for k in range(n):
        z=A[k][k]
        if z<=0:return False
        for i in range(k+1,n):
            for j in range(i,n):
                a=A[i][j]*z-A[i][k]*A[k][j]
                assert a%p==0
                A[i][j]=A[j][i]=a//p
        p=z
    return True
def verify(prob,x,archived,n):
    H,w,G,rho=prob; S=len(H[0])
    assert len(x)==2*S-2 and min(x)>=0 and all(x[S+j]<=x[j+2] for j in range(S-2))
    theta=[F(0)]+[r*F(v,1<<56) for r,v in zip(rho[1:],x[S:])]
    L=[F(v,1<<56) for v in x[:S]]
    val=sum(L)-sum(theta)
    if not (val>=0 and val*archived**2*10000<=n*Q**2):return None
    # Exact matrix, lower enclosure by flooring each entry and subtracting S ulps I.
    for q,h in enumerate(H):
        B=[[0]*S for j in range(S)]
        for i in range(S):
            for j in range(i,S):
                v=(L[i] if i==j else 0)-w[q]*h[i]*h[j]
                v-=sum(t*gt[q][i]*gt[q][j] for t,gt in zip(theta,G) if t and gt[q][j])
                B[i][j]=B[j][i]=(v*(1<<80))//1-(S if i==j else 0)
        if not pos(B):return None
    return val
def run(separate=False):
    start=time.monotonic()
    base,ok,bad=inputs(separate)
    prefix='separate_' if separate else ''
    waiting=sorted(set(base)-ok-bad,key=lambda k:int(base[k][-1])/(math.isqrt(k[3])*Q) if base[k][-1] else math.inf)
    hist=Counter();add=set(); examples=[]
    with open(HERE/(prefix+'qc.csv'),'w') as f:
        out=csv.writer(f)
        out.writerow(['circuit','den','family','m','d','mask','normalized_original','normalized_QC_candidate','status','optimizer_success','dual_numerators_2pow56'])
        for j,k in enumerate(waiting):
            if not base[k][-1]:
                hist['no_safe_prefix']+=1;out.writerow([*k,'','','no_safe_prefix','','']);continue
            U=int(base[k][-1]);n=k[3];u=U/(math.isqrt(n)*Q)
            P=problem(k,U,separate)
            x,rat,succ=propose(P)
            state='not_verified';dual=[]
            if rat*u<.01:
                dual=[round(float(t)*(1<<56)) for t in x]
                val=verify(P,dual,U,n)
                if val is not None:
                    state='extra_pass';add.add(k)
                    examples.append((u,math.sqrt(float(val))*u,k))
                else:state='verification_failed'
            out.writerow([*k,u,u*rat,state,int(succ),','.join(map(str,dual))])
            hist[state]+=1
            if (j+1)%200==0:print(j+1,hist,round(time.monotonic()-start,2),flush=True)
    assert len(waiting)==(2114 if separate else 1951) and not (add&bad)
    print('new certs',len(add),hist,Counter(k[0] for k in add),sorted(examples,reverse=True)[:4])
    def mins(keys):
        r=defaultdict(lambda:99)
        for k in keys:r[k[:-1]]=min(r[k[:-1]],k[-1].bit_count())
        return r
    a,b=mins(ok),mins(ok|add)
    result=dict(grid=len(base),excluded=len(bad),original_refined=len(ok),remaining=len(waiting),outcomes=hist,added_by_circuit=Counter(k[0] for k in add),total_passes=len(ok|add),min_promotions_lowered=sum(b[g]<a[g] for g in b),elapsed_seconds=time.monotonic()-start)
    print(result);(HERE/(prefix+'summary.json')).write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':run('--separate' in sys.argv)
