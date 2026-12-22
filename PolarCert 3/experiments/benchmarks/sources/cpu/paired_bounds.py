"""Verify rank-one perturbations under state-dependent norm budgets at tolerance 0.01."""
from fractions import Fraction as F
from math import isqrt
from collections import defaultdict, Counter
from pathlib import Path
import csv, sys

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent/'grid'/'configs'
sys.path.insert(0, str(CONFIG))
from config_sweep import CIRCUITS, spectrum, UNIT
Q=1<<128
def enclose(x):
    return int(x*Q//1),int(-((-x*Q)//1))
def abs_lower(x):
    return max(0,x[0],-x[1])
def make_plan(name,lam,n):
    resid, steps=CIRCUITS[name][0]
    assert not resid and n%len(lam)==0
    stages=[lam]
    register={0:0}
    seq=[]
    signs=[]
    for ix,(dst,i,r,a,b,c) in enumerate(steps,1):
        i,r=register[i],register[r]
        a,b,c=map(F,[a,b,c])
        stages.append([a*x*x+b*y+c for x,y in zip(stages[i],stages[r])])
        register[dst]=ix
        # Scalar updates on integer endpoints with denominator Q.
        den=max(a.denominator*Q,b.denominator,c.denominator)
        A,B,C=a*den/Q,b*den,c*den*Q
        assert all(v.denominator==1 for v in [A,B,C])
        seq.append((i,r,int(A),int(B),int(C),den))
    # A conservative sufficient range check for all unchanged components.
    assert max(abs(x) for row in stages for x in row)<65504
    energies=[(n//len(lam))*sum(x*x for x in row) for row in stages]
    for k,x in enumerate(lam):
        betas=[row[k] for row in stages]
        # Reverse-mode diagonal first derivative. Only sign selection uses this.
        h=[F(0)]*len(steps)+[F(1)]
        for t in range(len(steps),0,-1):
            i,r,*_=seq[t-1]
            a,b=map(F,steps[t-1][3:5])
            h[i]+=h[t]*2*a*betas[i]
            h[r]+=h[t]*b
        # Other eigenvectors include the remaining copies of this eigenvalue.
        radius=[isqrt((e-b*b)*Q*Q//1) for e,b in zip(energies,betas)]
        signed=[z if sign>=0 else -z for z,sign in zip(radius,h)]
        yield k,x,seq,signed,enclose(x),enclose(betas[-1])

def evolve(seq,x0,inj,ref):
    states=[(x0[0]+inj[0],x0[1]+inj[0])]
    for t,(i,r,a,b,c,d) in enumerate(seq,1):
        lo,hi=states[i]
        u,v=states[r]
        lower=abs_lower((lo,hi))**2
        upper=max(lo*lo,hi*hi)
        if a<0: lower,upper=upper,lower
        if b<0: u,v=v,u
        p=(a*lower+b*u+c)//d
        q=-(-(a*upper+b*v+c)//d)
        if max(abs(p),abs(q))>65504*Q: return 0
        states.append((p+inj[t],q+inj[t]))
    return abs_lower((states[-1][0]-ref[1],states[-1][1]-ref[0]))

def search(plan,mask,n):
    for k,lam,seq,signed,x0,ref in plan:
        xi=[(1 if s>=0 else -1)*(abs(s)>>(24 if mask&(1<<j) else 11)) for j,s in enumerate(signed)]
        for t in [-1,*range(len(xi))]:
            if t>=0 and not xi[t]:continue
            sub=xi if t==-1 else [v if j==t else 0 for j,v in enumerate(xi)]
            for direction in (1,-1):
                inj=[direction*z for z in sub]
                diff=evolve(seq,x0,inj,ref)
                if lam.numerator*diff**2*10000>lam.denominator*Q**2*n:
                    return k,t,direction,diff,','.join(map(str,inj))
    return None

def main():
    groups=defaultdict(list)
    with (CONFIG/'config_bounds.csv').open() as f:
        for row in csv.reader(f):
            if row[0]!='circuit':groups[tuple(row[:5])].append(row)
    assert len(groups)==160 and sum(map(len,groups.values()))==15360
    stats=Counter()
    with (HERE/'paired_bounds.csv').open('w',newline='') as f,(HERE/'minimum_counts.csv').open('w',newline='') as g:
        writer=csv.writer(f)
        case=csv.writer(g)
        keys=['circuit','denominator','family','m','distinct']
        writer.writerow(keys+['mask','fp32_writes','classification','eigen_index','site_or_minus1_for_all','global_sign','abs_delta_lower_times_2pow128','injections_times_2pow128'])
        case.writerow(keys+['lower_count','certified_count','closed','certified_mask'])
        for key,rows in groups.items():
            name,den,f,n,d=key
            n=int(n)
            lams=spectrum(int(den),int(d),f)
            plan=list(make_plan(name,lams,n))
            valid=[]
            unrefuted=[]
            assert len(rows)==2**len(plan[0][3])
            for row in rows:
                mask,writes=map(int,row[5:7])
                assert mask.bit_count()==writes
                cert=bool(row[9]) and int(row[9])*100<=UNIT*isqrt(n)
                # Check disjointness even on the already certified configurations.
                violation=search(plan,mask,n)
                assert not (cert and violation)
                cls='certified' if cert else ('excluded' if violation else 'undecided')
                if cert:valid.append((writes,mask))
                if not violation:unrefuted.append(writes)
                stats[cls]+=1
                writer.writerow([*key,mask,writes,cls,*(violation or ['']*5)])
            lb,ub=min(unrefuted),min(valid)[0]
            stats['closed']+=int(lb==ub)
            case.writerow([*key,lb,ub,int(lb==ub),min(valid)[1]])
    print(stats)

if __name__=='__main__':main()
