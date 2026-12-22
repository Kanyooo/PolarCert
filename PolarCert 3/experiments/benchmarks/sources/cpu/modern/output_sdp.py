"""Compare the plain product-of-balls SDP at the output vs QC with the SAME separate prefix bounds."""
from qc import *
sys.path.insert(0,str(ROOT/'solver'))
from refine import Refined

@lru_cache(None)
def plan(name,den,fam,d,n):
    lam,steps,m,stages,out,*_=build(name,den,fam,d)
    mult=n//d
    gram=c.fixed(c.sqrt_bounds(sum(x*x for x in lam)*mult)[1])
    norms=[c.fixed(t[1]*c.sqrt_bounds(F(mult))[1]) for t in m['traj']]
    return steps,stages,out,gram,norms,Refined(m['K2']),c.fixed(c.sqrt_bounds(max(lam))[1])

def evaluate(k,r):
    name,den,fam,n,d,mask=k
    steps,stages,out,gram,norms,solver,xmax=plan(name,den,fam,d,n)
    v=[c.write_budget(gram,n,mask&1)];rad={0:v[0]}
    for j,(dest,i,_,aa,_,_) in enumerate(steps):
        z=c.product(c.fixed(abs(F(aa))),c.product(rad[i],rad[i]))
        lin=sum(c.product(x,y) for x,y in zip(v,stages[j].row_max))
        eps=c.write_budget(norms[j]+lin+z,n,mask&(2<<j))
        if eps is None:
            assert not r[-1]
            return None,None,None,None
        v.append(eps+z);rad[dest]=lin+z+eps
    assert sum(c.product(x,y) for x,y in zip(v,out.row_max))==int(r[-1])
    old=c.product(xmax,rad[steps[-1][0]])
    L,_,U=super(Refined,solver).evaluate(v,v)
    t=math.isqrt(n)*Q
    if L*100<=t<U*100:
        L,_,U=solver.evaluate(v,v)
    assert not (L*100<=t<U*100)
    return old,L,U,int(r[-1])

def run():
    base,oks,bad=inputs(True)
    qc=load(HERE/'separate_qc.csv')
    qcset=oks|{k for k,r in qc.items() if r[8]=='extra_pass'}
    passed=set();loose=set()
    with open(HERE/'output_sdp.csv','w') as f:
        w=csv.writer(f)
        w.writerow(['name','den','family','m','d','mask','simple_right_norm_U_2pow96','sdp_L_2pow96','sdp_U_2pow96','separate_U_2pow96'])
        for k,r in base.items():
            a,l,u,s=evaluate(k,r);w.writerow([*k,a,l,u,s])
            t=math.isqrt(k[3])*Q
            if u is None:continue
            if a*100<=t:loose.add(k)
            if u*100<=t:passed.add(k)
    assert not passed&bad and loose<=oks<=passed
    data=dict(loose=len(loose),separate=len(oks),sdp_at_output=len(passed),per_circuit=Counter(k[0] for k in passed),sdp_only=len(passed-qcset),qc_only=len(qcset-passed))
    print(data)
    (HERE/'output_sdp.json').write_text(json.dumps(data,indent=2)+'\n')
if __name__=='__main__':run()
