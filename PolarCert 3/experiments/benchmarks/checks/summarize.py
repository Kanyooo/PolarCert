"""Rebuild the manuscript tables from result files. Standard library, Python 3.10+."""
from pathlib import Path
import math, csv, json, statistics as st
from collections import defaultdict,Counter
from decimal import Decimal
D=Path(__file__).resolve().parents[1]
R=D/'sources'/'cpu'
T=D/'tables'
A=D/'records'
Q=2**96
def rows(p):
    with p.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))
def write(p,h,rr):
    with (T/p).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(h)
        w.writerows(rr)
def key(row):return (row[0],int(row[1]),row[2],*map(int,row[3:6]))
def read(p):
    with p.open(newline='') as f:
        it=csv.reader(f);next(it)
        return list(it)
def bound(rr,j):
    return {key(r) for r in rr if r[j] and 100*int(r[j])<=Q*math.isqrt(int(r[3]))}
base=read(R/'baselines/bounds.csv')
grid={key(r) for r in base}
assert len(grid)==len(base)==15360
groups=sorted({k[:-1] for k in grid})
assert len(groups)==160
sets={label:bound(base,i) for i,label in [(6,'norm'),(7,'local'),(9,'source'),(11,'trace_capped')]}
for label in ('output','stepwise'):
    rr=read(A/(label+'_check.csv'))
    assert {key(r) for r in rr}==grid and len(rr)==len(grid)
    sets[label]=bound(rr,6)
    assert sets[label]=={key(r) for r in rr if int(r[7])}
old_output=read(R/'modern/output_sdp.csv')
assert sets['output']==bound(old_output,8)
assert sets['source']==bound(old_output,9)
refined=bound(base,12)|{key(r) for r in read(R/'solver/boundary_cases.csv') if r[9]=='pass'}
assert sets['stepwise']==refined
direct=defaultdict(set)
for row in read(R/'paired_bounds.csv'):
    if row[7]=='excluded':
        k=key(row)
        direct[k[:-1]].add(k[-1])
excluded={k for k in grid if any(k[-1]&m==k[-1] for m in direct[k[:-1]])}
assert len(excluded)==11145 and sum(map(len,direct.values()))==11096
qq=read(R/'modern/verified.csv')
assert all(Decimal(r[-1])<=Decimal('0.01') for r in qq)
for lab,tag in [('source','separate'),('stepwise','joint')]:
    plus={key(r[1:]) for r in qq if r[0]==tag}
    assert not plus&sets[lab]
    sets[lab+'_qc']=sets[lab]|plus
assert sets['source']<=sets['output']<=sets['stepwise']<=sets['stepwise_qc']
assert sets['output']<=sets['source_qc']<=sets['stepwise_qc']
def mins(kk):
    v={}
    for k in kk:
        g=k[:-1]
        v[g]=min(v.get(g,(99,999)),(k[-1].bit_count(),k[-1]))
    return v
lower=mins(grid-excluded)
up={nm:mins(x) for nm,x in sets.items()}
summary=[]
for lab,X in sets.items():
    assert X<=grid and not X&excluded
    a=up[lab]
    gaps=Counter(a[g][0]-lower[g][0] for g in a)
    assert min(gaps)>=0
    summary.append([lab,len(X),len(a),sum(v for v,k in a.values()) if len(a)==160 else '',gaps[0],gaps[1],len(grid-excluded-X)])
write('finite.csv',['method','certified','cases_with_certificate','sum_min_fp32_if_all_160','min_proved','gap_one','undecided'],summary)
fields=['circuit','den','family','m','distinct']
write('minima.csv',fields+['lower_bound']+[c for lab in up for c in (lab,lab+'_mask')],
    [[*g,lower[g][0],*(v for lab in up for v in up[lab].get(g,('','')))] for g in groups])
comps=[]
for l,r in [('source','output'),('output','stepwise'),('source','stepwise'),('stepwise','stepwise_qc'),('source','stepwise_qc'),('source_qc','stepwise_qc'),('trace_capped','stepwise')]:
    diff=Counter(up[l][g][0]-up[r][g][0] for g in groups)
    assert set(diff)<={0,1}
    comps.append([l,r,len(sets[r]-sets[l]),len(sets[l]-sets[r]),diff[1],diff[0]])
write('paired.csv',['from','to','new_passes','lost_passes','one_less_fp32','same_fp32'],comps)
write('classification.csv',fields+['mask','excluded']+list(sets),
    [[*k,int(k in excluded),*[int(k in x) for x in sets.values()]] for k in sorted(grid)])
print('finite',summary,'pairs',comps)
j=R/'jkn'
p=rows(j/'per_case.csv')
records=[]
for name in ('original','blocks','socp','mw','exchange'):
    rr=[r for r in p if r['method']==name]
    ok=[r for r in rr if r['passed']=='1']
    assert len(rr)==len({(r['n'],r['circuit'],r['profile']) for r in rr})
    assert all(float(r['worst_gap'])<=1e-6 for r in ok)
    records.append([name,len(rr),len(ok),max(int(r['n']) for r in rr),max(float(r['worst_gap']) for r in rr)])
write('first_order.csv',['method','tested','passed','largest_m','max_gap_including_unfinished'],records)
assert len(rows(j/'interval_overlap.csv'))==72 and all(float(x['common_L'])<=float(x['common_U']) for x in rows(j/'interval_overlap.csv'))
times=defaultdict(list)
for r in rows(j/'inclusive.csv'):
    assert float(r['gap'])<=1e-6
    times[int(r['n']),r['method']].append(r)
comparisons=[]
for n in sorted({n for n,m in times}):
    a,b=(times[n,k] for k in ['socp','exchange'])
    assert len(a)==len(b)==3
    t1,t2=[st.median(float(x['total_ms']) for x in z) for z in [a,b]]
    m1,m2=[max(float(x['peak_mib']) for x in z) for z in [a,b]]
    comparisons.append([n,t1,t2,t1/t2,m1,m2,100*(1-m2/m1)])
write('inclusive.csv',['m','socp_ms','exchange_ms','speed_ratio','socp_mib','exchange_mib','rss_reduction_pct'],comparisons)
print('fixed budgets',records)
