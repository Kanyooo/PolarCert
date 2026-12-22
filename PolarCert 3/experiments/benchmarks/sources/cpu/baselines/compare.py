"""Compare error propagation rules on the same storage assignments."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import isqrt
import csv,sys
HERE=Path(__file__).resolve().parent
GRID=HERE.parents[1]/'grid'/'configs'
sys.path.insert(0,str(GRID))
import config_sweep as c
from config_sweep import fixed,sqrt_up,write_budget,product,UNIT,ceiling

class TracePlan:
    """Classical trace weights for outer ellipsoids restricted to our shared diagonal representation."""
    def __init__(self,kernel2,pairs,reps):
        self.rows=[[fixed(z) for z in row] for row in kernel2]
        self.maxgain=[sqrt_up(max(row)*UNIT) for row in self.rows]
        # Reconstruct the trace on the full symmetric space, not merely on compressed coordinates.
        multiplicities=[reps**2 if i!=j else reps*(reps+1)//2 for i,j in pairs]
        m=reps*isqrt(2*len(pairs)) # d=number of distinct eigenvalues
        assert sum(multiplicities)==m*(m+1)//2
        self.factors=[sqrt_up(UNIT*sum(z*q for z,q in zip(row,multiplicities))) for row in self.rows]
    def apply(self,v,method):
        separate=sum(product(b,g) for b,g in zip(v,self.maxgain))
        if method=='separate':return separate
        weights=[b*f for b,f in zip(v,self.factors)]
        W=sum(weights)
        if W==0:return 0
        # Positive integer weights / W form an exact feasible simplex point.
        sums=[0]*len(self.rows[0])
        for row,b,w in zip(self.rows,v,weights):
            if not w:continue
            numer=b*b*W
            sums=[x+ceiling(z*numer,w*UNIT) for x,z in zip(sums,row)]
        trace=sqrt_up(max(sums))
        return trace if method=='trace' else min(trace,separate)

def plan(group):
    circuit,den,d,family=group
    lam=c.spectrum(den,d,family);steps=c.CIRCUITS[circuit][0][1]
    model=c.rational_model(lam,steps)
    vals={0:lam}
    local=[]
    for t,(dst,i,r,aa,bb,cc) in enumerate(steps):
        a,b,e=map(F,(aa,bb,cc))
        # Local divided difference for g(B)=a B^2 + b B + cI at one shared parent.
        # When its two inputs differ, apply triangle bounds for their two errors.
        local.append(fixed(max(abs(2*a*x+b) for x in vals[i])) if i==r else None)
        vals[dst]=[a*x*x+b*y+e for x,y in zip(vals[i],vals[r])]
    for n in [16,256,4096,16384]:
        rep=n//d
        prefix=[TracePlan(rows[:-1],model['pairs'],rep) for rows in model['prefixes']]
        out=TracePlan(model['K2'],model['pairs'],rep)
        factor=c.sqrt_bounds(F(rep))[1]
        gram=fixed(c.sqrt_bounds(sum(x*x for x in lam)*rep)[1])
        traj=[(fixed(M),fixed(V*factor)) for M,V in model['traj']]
        X=fixed(c.sqrt_bounds(max(lam))[1])
        for mode in ('norm','local','separate','trace','trace_cap'):
            states={}
            for j in [0,1]:
                g=write_budget(gram,n,j)
                states[j]=([g],{0:g})
            for t,(dest,i,r,aa,bb,_) in enumerate(steps):
                new={}
                M,V=traj[t]
                a,b=fixed(abs(F(aa))),fixed(abs(F(bb)))
                for mask,(v,rad) in states.items():
                    q=product(a,product(rad[i],rad[i]))
                    if mode=='local' and i==r:
                        lin=product(local[t],rad[i])
                    elif mode in ('local','norm'):
                        lin=product(2*a,product(M,rad[i]))+product(b,rad[r])
                    else:
                        lin=prefix[t].apply(v,mode)
                    pre=q+lin
                    for first in (0,1):
                        e=write_budget(V+pre,n,first)
                        if e is not None:
                            new[mask|(first<<(t+1))]=(v+[q+e],{**rad,dest:pre+e})
                states=new
            for mask in range(2<<len(steps)):
                upper=None
                if mask in states:
                    v,rad=states[mask]
                    upper=product(X,rad[steps[-1][0]]) if mode in ('local','norm') else out.apply(v,mode)
                yield (circuit,den,family,n,d,mask),mode,upper

def read(path):
    with open(path) as f:return list(csv.reader(f))[1:]
def key(r):return r[0],int(r[1]),r[2],int(r[3]),int(r[4]),int(r[5])
def main():
    records={key(r):{'archived_norm':int(r[7]) if r[7] else None,'output_only':int(r[8]) if r[8] else None,'joint':int(r[9]) if r[9] else None} for r in read(GRID/'config_bounds.csv')}
    groups=sorted({(circuit,den,d,family) for circuit,den,family,m,d,mask in records})
    for group in groups:
        for key_,mode,upper in plan(group):
            assert mode not in records[key_]
            records[key_][mode]=upper
    assert len(records)==15360
    cases=defaultdict(dict)
    modes=['norm','local','output_only','separate','trace','trace_cap','joint']
    exclusions=defaultdict(set)
    for row in read(HERE.parent/'paired_bounds.csv'):
        if row[7]=='excluded':exclusions[key(row)[:-1]].add(int(row[5]))
    with open(HERE/'bounds.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['circuit','den','family','m','d','fp32_mask']+[a+'_abs_upper_times_2pow96' for a in modes])
        for k,r in records.items():
            assert r['norm']==r['archived_norm']
            if r['norm'] is not None:assert r['local']<=r['norm']
            if r['separate'] is not None:assert r['trace_cap']<=r['separate']
            if r['trace'] is not None:assert r['trace_cap']<=r['trace']
            if any(v is not None and 100*v<=isqrt(k[3])*UNIT for v in r.values()):
                assert not any(k[-1]&b==k[-1] for b in exclusions[k[:-1]])
            cases[k[:-1]][k[-1]]=r
            writer.writerow([*k,*[r[a] for a in modes]])
    with open(HERE/'summary.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['normalized_tolerance','circuit','method','layouts','passes','cases','cases_with_pass','joint_only','comparator_only','both_pass','min_writes_joint_less','min_writes_tied','min_writes_joint_more','joint_only_cases','comparator_only_cases'])
        for inv in (100,1000,10):
            for circuit in ('all',*c.CIRCUITS):
                for mode in modes:
                    counter=Counter()
                    for g,layouts in cases.items():
                        if circuit!='all' and circuit!=g[0]: continue
                        passed=lambda u: u is not None and inv*u<=isqrt(g[3])*UNIT
                        old={m for m,v in layouts.items() if passed(v[mode])}
                        joint={m for m,v in layouts.items() if passed(v['joint'])}
                        counter['total']+=len(layouts);counter['pass']+=len(old)
                        counter['case']+=1;counter['covered']+=bool(old)
                        counter['extra']+=len(joint-old);counter['lost']+=len(old-joint);counter['both']+=len(old&joint)
                        if old and joint:
                            delta=min(z.bit_count() for z in joint)-min(z.bit_count() for z in old)
                            counter['less' if delta<0 else 'same' if delta==0 else 'more']+=1
                        counter['newcase']+=bool(joint and not old);counter['lostcase']+=bool(old and not joint)
                    if inv==100 and circuit=='all':
                        if mode in ('norm','output_only','separate','joint'):assert counter['pass']==dict(norm=569,output_only=806,separate=2101,joint=2261)[mode]
                        print(mode,dict(counter),flush=True)
                    writer.writerow([1/inv,circuit,mode,*[counter[x] for x in ['total','pass','case','covered','extra','lost','both','less','same','more','newcase','lostcase']]])
if __name__=='__main__':main()
