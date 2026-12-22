"""Audit all certificates and build matched comparisons. Timings exclude shared inputs."""
import csv,math,statistics,json
from pathlib import Path
from collections import defaultdict
D=Path(__file__).resolve().parent
def save(fn,rows):
    if rows:
        with open(D/fn,'w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def med(it):return statistics.median(it)
mem={};rows=defaultdict(list)
for p in sorted((D/'raw').glob('*_1e-06.csv')):
    if len(p.read_text().splitlines())!=25:
        print('partial',p.name);continue
    r=json.loads(p.with_suffix('.json').read_text())
    key=(r['n'],r['method'])
    mem[key]=r
    with open(p) as f:
        for t in csv.DictReader(f):
            assert int(t['n'])==key[0] and t['method']==key[1]
            assert 0<float(t['lower'])<=float(t['upper'])
            gap=1-float(t['lower'])/float(t['upper'])
            assert abs(gap-float(t['gap']))<1e-13 and bool(int(t['passed']))==(float(t['gap'])<=1e-6)
            rows[key[0],t['circuit'],t['profile'],key[1]].append(t)
stats=defaultdict(list);byinput=defaultdict(list)
for (n,c,p,m),ts in sorted(rows.items()):
    assert len(ts)==3
    rec=dict(n=n,circuit=c,profile=p,method=m,channels=n*(n+1)//2,passed=int(all(int(t['passed']) for t in ts)),
        wall_ms=med(float(t['wall_ms']) for t in ts),cpu_ms=med(float(t['cpu_ms']) for t in ts),
        lower=max(float(t['lower']) for t in ts),upper=min(float(t['upper']) for t in ts),
        worst_gap=max(float(t['gap']) for t in ts),max_iter=max(int(t['iterations']) for t in ts),max_retry=max(int(t['retries']) for t in ts))
    byinput[n,c,p].append(rec);stats[n,m].append(rec)
audit=[]
for (n,c,p),items in sorted(byinput.items()):
    lo=max(r['lower'] for r in items);hi=min(r['upper'] for r in items)
    assert lo<=hi,(n,c,p,lo,hi)
    audit.append(dict(n=n,circuit=c,profile=p,methods=len(items),passed=sum(r['passed'] for r in items),common_L=lo,common_U=hi,relative_gap=1-lo/hi))
save('interval_overlap.csv',audit)
save('per_case.csv',[r for items in byinput.values() for r in items])
data=[];paired=[]
for (n,m),rs in sorted(stats.items()):
    assert len(rs)==8
    ref=mem[n,m]
    primary=next(r for r in rs if r['profile']=='uniform16' and r['circuit']=='PS3-64')
    assert primary['lower']<=ref['upper'] and primary['upper']>=ref['lower']
    ok=sum(r['passed'] for r in rs)
    summary=dict(n=n,channels=n*(n+1)//2,method=m,converged=ok,total=len(rs),
          median_wall_ms=med(r['wall_ms'] for r in rs) if ok==8 else '',worst_wall_ms=max(r['wall_ms'] for r in rs),
          max_gap=max(r['worst_gap'] for r in rs),peak_rss_mib=ref['peak_rss_mib'],increase_hwm_mib=ref['increase_mib'],
          ps364_uniform_ms=primary['wall_ms'],ps364_gap=primary['worst_gap'],ps364_cold_ms=ref['wall_ms'],
          before_mib=ref['before_hwm_mib'],profile='PS3-64_uniform16_for_RSS')
    data.append(summary)
    print(n,m,ok,*[round(x,5) if x!='' else 'NA' for x in [summary['median_wall_ms'],primary['wall_ms'],summary['peak_rss_mib'],summary['increase_hwm_mib']]],'gap',f"{summary['max_gap']:.3g}")
    if m not in ('blocks','original','socp'):continue
    for which in ('exchange','mw'):
        if (n,which) not in stats:continue
        speed=[]
        for r in rs:
            o=next(t for t in byinput[n,r['circuit'],r['profile']] if t['method']==which)
            if r['passed'] and o['passed']:speed.append(r['wall_ms']/o['wall_ms'])
        if speed:paired.append(dict(n=n,base=m,method=which,both_pass=len(speed),min_ratio=min(speed),median_ratio=med(speed),max_ratio=max(speed),faster=sum(s>1 for s in speed)))
save('results.csv',data);save('pairwise.csv',paired)
