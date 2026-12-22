"""Recompute the comparisons from raw per-input records, independent of report.py."""
import csv, json, statistics as st, itertools, math
from pathlib import Path
d=Path('work/full')
jobs=json.loads((d/'configuration.json').read_text())['jobs']
selected='111110110000'; early='111111100000'
records=[]
for job in jobs:
 obj=json.loads((d/'results'/(job['id']+'.json')).read_text())
 for scheme,row in obj['data'].items():
    assert all(x is not None and math.isfinite(x) for pair in row.values() for x in pair)
    records.append((job,scheme,row,obj['timings'].get(scheme)))
def compare(rows):
    x=[r[2] for r in rows]
    assert len(set(tuple(sorted(r)) for r in x))==1
    for idx,mode in enumerate(['replay','native']):
        for mask in sorted(x[0]):
            a=[r[selected][idx] for r in x];b=[r[mask][idx] for r in x]
            yield [mode,mask,len(a),st.median(b),max(b),sum(v>.01 for v in b),sum(u<v for u,v in zip(a,b)),sum(u==v for u,v in zip(a,b)),st.median(100*(1-u/v) for u,v in zip(a,b))]
with open(d/'summary'/'paired_comparison.csv','w') as f:
 w=csv.writer(f);w.writerow('group path baseline pairs median max above_tolerance wins_selected ties median_reduction_pct'.split())
 for stage in ['A','B']:
    group=[r for r in records if r[0]['stage']==stage]
    for m in [0]+sorted(set(r[0]['m'] for r in group)):
        rows=[r for r in group if not m or r[0]['m']==m]
        stats=list(compare(rows))
        for line in stats:w.writerow([stage+str(m or '_all')]+line)
        for path in ['replay','native']:
            z=[r for r in stats if r[0]==path]
            ranks={r[1]:1+sum(x[4]<r[4] for x in z) for r in z}
            if stage=='A':print(stage,m,path,[(k,ranks[k]) for k in (selected,early)],'best',min(z,key=lambda x:x[4])[1])
            if m==0 and stage=='A':
                with open(d/'summary'/'A_rankings.csv') as f2:
                    a={r['mask']:int(r['sample_rank']) for r in csv.DictReader(f2) if r['path']==path and r['scheme']=='worst_of_four'}
                    assert ranks==a and len(a)==792
            if m==0 and stage=='B':
                for r in z:print(*r)
    if stage=='B':
        ts=[r[3] for r in group if r[3]]
        assert len(ts)==128
        for k in sorted(ts[0]):
            def med(t,k,i):return st.median(e[i] for e in t[k])
            print('median paired ratio selected /',k,'runtime and memory',*[round(st.median(med(t,selected,i)/med(t,k,i) for t in ts),4) for i in [0,1]])
        for i in sorted({r[0]['rank'] for r in group if r[3]}):
            sub=[r for r in group if r[0]['rank']==i and r[3]]
            print('rank',i,'timed pairs',len(sub),'selected / FP32',st.median(med(t,selected,0)/med(t,'1'*12,0) for _,_,_,t in sub))
