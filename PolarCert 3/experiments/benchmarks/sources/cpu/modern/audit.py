"""Recheck recorded multipliers without running the optimizer or the original PSD test."""
from qc import HERE,ROOT,load,inputs,problem,F,Q,math,csv,json,defaultdict,Counter
Z=1<<96

def strict_pd(M):
    # Exact rational Schur complements in reverse order on a dyadic lower matrix.
    while M:
        d=M[-1][-1]
        assert d>0
        M=[[M[i][j]-row[-1]*col[-1]/d for j,col in enumerate(M[:-1])] for i,row in enumerate(M[:-1])]

def verify_again(k,U,dual,sep):
    h,w,g,rho=problem(k,U,sep)
    S=len(h[0])
    x=[F(int(t),1<<56) for t in dual.split(',')]
    assert len(x)==2*S-2 and min(x)>=0
    p=[0,0]+x[S:]
    assert all(t<=b for t,b in zip(p,x[:S]))
    coeff=[a*b for a,b in zip(p[1:],rho)]
    v=sum(x[:S])-sum(coeff)
    n=k[3]
    assert 0<=10000*U*U*v<=n*Q*Q
    # Round each term separately to the nearest grid value using 96 bits.
    # The matrix error is at most S*(S/2) ulps in spectral norm after nearest rounding.
    for q in range(len(w)):
        rows=[(w[q],h[q])]+[(a,H[q]) for a,H in zip(coeff,g) if a]
        A=[[F(0)]*S for _ in range(S)]
        for i in range(S):
            for j in range(i,S):
                k0=sum(round(a*t[i]*t[j]*Z) for a,t in rows if t[i] and t[j])
                A[i][j]=A[j][i]=((x[i]*Z-S*S) if i==j else 0)-F(k0)
        strict_pd(A)
    top=10**12
    upper=1+math.isqrt((v*U**2*top**2)//(n*Q**2))
    assert upper*100<=top
    return f'{upper/top:.12f}'

def counts(keys):
    result=defaultdict(lambda:99)
    for k in keys:result[k[:-1]]=min(result[k[:-1]],k[-1].bit_count())
    assert len(result)==160
    return result
def pairs(X,Y):
    a,b=counts(X),counts(Y)
    return dict(passes_left=len(X),passes_right=len(Y),only_left=len(X-Y),only_right=len(Y-X),lower_min_left=sum(a[g]<b[g] for g in a),lower_min_right=sum(b[g]<a[g] for g in a))

def go():
    passes={}
    with open(HERE/'verified.csv','w') as fh:
        row=csv.writer(fh)
        row.writerow(['prefix','circuit','den','family','m','d','mask','normalized_upper_roundup_12dp'])
        for sep,label,prefix in [(False,'joint',''),(True,'separate','separate_')]:
            base,ok,bad=inputs(sep)
            qc=load(HERE/(prefix+'qc.csv'))
            assert set(qc)==set(base)-ok-bad
            gain=set()
            for k,r in qc.items():
                if r[8]=='extra_pass':
                    U=int(base[k][-1])
                    u=verify_again(k,U,r[10],sep)
                    row.writerow([label,*k,u]);gain.add(k)
            passes[label]=ok
            passes[label+'_qc']=ok|gain
            print(label,len(gain),flush=True)
    assert all(not(s&bad) for s in passes.values())
    lower=counts(set(base)-bad)
    totals={}
    for name,keys in passes.items():
        a=counts(keys)
        totals[name]={'passes':len(keys),'by_circuit':Counter(k[0] for k in keys),'gap_to_lower':Counter(a[g]-lower[g] for g in a)}
    for i,j in [('joint_qc','separate_qc'),('joint','separate_qc'),('joint_qc','joint')]:
        totals[i+'_vs_'+j]=pairs(passes[i],passes[j])
    print(totals)
    (HERE/'audit.json').write_text(json.dumps(totals,indent=2)+'\n')
if __name__=='__main__':go()
