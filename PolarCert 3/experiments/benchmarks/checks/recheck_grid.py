"""Recheck the exchange solver within the finite-error recurrences using outward integer arithmetic."""
from pathlib import Path
from math import isqrt
import sys,csv,json
from collections import Counter
D=Path(__file__).resolve().parent
R=D.parent/'sources'/'cpu'
sys.path[:0]=[str(R/'jkn'),str(R/'costs'),str(R/'modern')]
import core, benchmark as bm, qc, config_sweep as c
import numpy as np
Q=c.UNIT
def refine_exchange(H,tol=1.e-7):
    # Identical exchange iteration as jkn/core.py with a raised cap for exceptional cases.
    S,Q=H.shape
    p=np.zeros(Q)
    p[int(np.argmax(np.sqrt(H).sum(axis=0)))]=1.
    for it in range(1,50001):
        value=H@p;s=np.sqrt(np.maximum(value,1.e-190))
        grad=(1./s)@H
        a=int(np.argmax(grad))
        if grad[a]<=s.sum()*(1.+1.95*tol) or it==50000:break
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
    return p,s,it,'converged' if it<50000 else 'iteration_limit'

class Exchange(c.Gain):
    def __init__(self,rows):
        super().__init__(rows)
        self.lo=[[int(t*Q//1) for t in row] for row in rows]
    def __call__(self,v):
        active=[int(j) for j in self.active if v[j]]
        cap=sum(c.product(v[i],self.row_max[i]) for i in active)
        if len(active)<2:return cap
        b=np.array([v[j] for j in active],float)
        H=self.a[active]*(b[:,None]/b.max())**2
        p,s,it,status=core.spectral((None,None,H),1.e-6,'exchange')
        def enclose_pair(p,s):
            weights=[max(1,round(float(f)*(1<<60))) for f in s/s.sum()]
            pairs=[(q,round(float(x)*(1<<60))) for q,x in enumerate(p) if x>0]
            den=sum(z for q,z in pairs); assert den>0
            terms=[0]*len(p);L=0
            for j,a in zip(active,weights):
                terms=[x+c.ceiling(y*v[j]**2,a) for x,y in zip(terms,self.rows[j])]
                low=isqrt(Q*sum(self.lo[j][q]*z for q,z in pairs)//den)
                L+=v[j]*low//Q
            U=min(cap,c.sqrt_up(c.ceiling(max(terms)*sum(weights),Q)))
            assert 0<=L<=U
            return L,U
        L,U=enclose_pair(p,s)
        if 10**6*(U-L)>U:
            old=(U-L)/U
            p2,s2,it2,status2=refine_exchange(H)
            lo,hi=enclose_pair(p2,s2)
            L,U=max(lo,L),min(hi,U)
            assert 0<=L<=U
            item=[mode,*group,n,len(v),it,old,it2,(U-L)/U]
            print(item,flush=True)
            exceptions.append(item)
        stats['worst_final_gap']=max(stats['worst_final_gap'],(U-L)/U)
        stats['calls']+=1; stats['iteration_limit']+=int(it>=500)
        stats['gap_above_1e-6']+=int(10**6*(U-L)>U)
        return U
def main():
    global stats,group,mode,n,exceptions
    exceptions=[]
    grid,ref,bad=qc.inputs()
    refout={k for k,r in qc.load(R/'modern'/'output_sdp.csv').items() if r[8] and int(r[8])*100<=Q*isqrt(k[3])}
    result={}
    bm.Gain=Exchange
    for mode,reference in [('output',refout),('stepwise',ref)]:
        stats=Counter();ok=set();seen=set()
        with open(D.parent/'records'/(mode+'_check.csv'),'w') as f:
            w=csv.writer(f);w.writerow(['circuit','den','family','m','d','mask','U_times_2pow96','passed'])
            for group in bm.GROUPS:
                name,den,d,fam=group
                for n,g,prog,scale,out in bm.prepare('stage_joint',group):
                    if mode=='output':
                        prog=[(*step[:-1],lambda v,h=step[-1]:sum(c.product(a,b) for a,b in zip(v,h.row_max))) for step in prog]
                    values,number=bm.enumerate_case(n,g,prog,scale,out)
                    for mask,U in enumerate(values):
                        key=(name,den,fam,n,d,mask);seen.add(key)
                        if U is not None and U*100<=Q*isqrt(n):ok.add(key)
                        w.writerow([*key,U,int(key in ok)])
        assert set(grid)==seen and not ok&bad
        result[mode]=dict(total=len(seen),passes=len(ok),prior_refined_passes=len(reference),only_new=sorted(ok-reference),only_old=sorted(reference-ok),**stats)
        print(mode,result[mode],flush=True)
    (D.parent/'tables'/'gap_review.json').write_text(json.dumps(result,indent=2)+'\n')
    with (D.parent/'tables'/'exceptional_calls.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['version','circuit','den','d','family','m','budget_length','exchange_iterations','initial_gap','exchange_iterations_on_rerun','final_gap'])
        w.writerows(exceptions)
if __name__=='__main__':main()
