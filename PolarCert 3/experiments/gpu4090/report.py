"""Validate every expected key and write paired statistics. Works without a GPU."""
import sys, math, tarfile, hashlib, statistics as stats
import numpy as np
from plan import *

root=Path(sys.argv[1])
cfg=load(root/'configuration.json')
mode=cfg['mode']; count=cfg['workers']
cases=jobs(mode,count)
assert cfg['files']==fingerprint() and cfg['jobs']==cases
out=root/'summary';out.mkdir(exist_ok=True)
files=[]
def export(name,cols):
    f=(out/(name+'.csv')).open('w',newline='')
    files.append(f)
    w=csv.writer(f);w.writerow(cols.split())
    return w.writerow
def check(x):return isinstance(x,(int,float)) and math.isfinite(x) and x>=0
def quant(xs):
    xs=[x for x in xs if math.isfinite(x)]
    return np.percentile(xs,[25,50,75]).tolist() if xs else [None]*3
def ranks(x):
    s=np.sort(x)
    lo=s.searchsorted(x)
    return lo+1,s.searchsorted(x,side='right')-lo
def val(x):return x if x is not None else float('inf')
def reductions(x,b):
    ok=(b>0)&np.isfinite(x)&np.isfinite(b)
    return int((x<b).sum()),int(ok.sum()),quant(100*(1-x[ok]/b[ok]))[1]
assert {p.stem for p in (root/'results').glob('*.json')}=={t['id'] for t in cases}
for k in range(count):
    env=load(root/f'device{k}.json');assert env['rank']==k
    if mode=='full':assert '4090' in env['gpu']
write_raw=export('paired_errors','case m n family seed scheme mask replay native output_distance replay_once_ms native_once_ms')
write_t=export('timing','case m n family scheme mask rounds q25_ms median_ms q75_ms median_extra_MiB speedup_vs_FP32')
write_x=export('inputs','case rank m n family seed sigma_lower sigma_upper sha256 wall_seconds')
write_a=export('A_rankings','path scheme mask inputs configs sample_max sample_rank tied_at_max ratio_to_best q25_rank median_rank q75_rank top10_fraction failures_over_0.01')
write_i=export('A_per_input','case path scheme mask worst_error rank ties best_mask best_error')
write_b=export('B_comparison','m path scheme mask pairs finite_median maximum failures_over_0.01 nonfinite wins_vs_FP16 valid1 median_reduction_vs_FP16_pct wins_vs_first7 valid2 median_reduction_vs_first7_pct')
write_d=export('path_gap','stage m mask pairs finite_median_distance max_distance native_larger valid_ratio median_native_increase_pct')
total=bad=rounds=0
data={'A':[],'B':[]}
times={}
for t in cases:
    obj=load(root/'results'/(t['id']+'.json'))
    assert obj['case']==t and set(obj['data'])==set(schemes)
    m,n=t['m'],t['n'];meta=obj['input']
    assert .375<=meta['sigma_min']<=meta['sigma_max']<=.75 and len(meta['sha256'])==64
    write_x([t['id'],t['rank'],m,n,t['family'],t['seed'],meta['sigma_min'],meta['sigma_max'],meta['sha256'],obj['wall_s']])
    times[m,n]=obj['wall_s']
    ms=choices(mode,t)
    assert set(obj['timings'])==(set(schemes) if timed(t) else set())
    array=np.empty((4,len(ms),3))
    for i,name in enumerate(schemes):
        rows=obj['data'][name]
        assert set(rows)==set(ms)
        for j,mask in enumerate(ms):
            row=rows[mask]
            assert len(row)==5 and all(x is None or check(x) for x in row[:3]) and all(check(x) for x in row[3:])
            write_raw([t['id'],m,n,t['family'],t['seed'],name,mask,*row])
            array[i,j]=list(map(val,row[:3]))
            bad+=sum(x is None for x in row[:2]);total+=2
        if timed(t):
            ts=obj['timings'][name]
            assert set(ts)==set(ms)
            for r in range(repetitions(mode)):assert sorted(ts[k][r][2] for k in ms)==list(range(len(ms)))
            baseline=stats.median(r[0] for r in ts['1'*12])
            for k,v in ts.items():
                assert len(v)==repetitions(mode) and all(check(dt) and dt>0 and (check(mem) or mode=='cpu') for dt,mem,_ in v)
                q=quant([r[0] for r in v])
                write_t([t['id'],m,n,t['family'],name,k,len(v),*q,stats.median(r[1] for r in v) if mode!='cpu' else None,baseline/q[1]])
                rounds+=len(v)
    data[t['stage']].append((t,array))
lines=[f'{mode}: {len(cases)} inputs; {total} evaluations; {bad} nonfinite outputs; {rounds} timed repeats']
for stage,items in data.items():
    ms=choices(mode,items[0][0]); arr=np.stack([a for t,a in items])
    dims=np.array([t['m'] for t,a in items])
    for m in sorted(set(dims)):
        block=arr[dims==m].reshape(-1,len(ms),3)
        for j,k in enumerate(ms):
            x,y,z=block[:,j,:].T
            ok=(x>0)&np.isfinite(x)&np.isfinite(y)
            write_d([stage,m,k,len(z),quant(z)[1],max(z),int((y>x).sum()),int(ok.sum()),quant(100*(y[ok]/x[ok]-1))[1]])
    for p,path in enumerate(['replay','native']):
        for i,name in enumerate((*schemes,'worst_of_four')):
            x=arr[:,i,:,p] if i<4 else arr[:,:,:,p].max(axis=1)
            if stage=='A':
                worst=x.max(axis=0);r,ties=ranks(worst);best=worst.min()
                rs=[]
                for (t,_),row in zip(items,x):
                    rr,tt=ranks(row);rs.append(rr)
                    for k in (pick,first):
                        j=ms.index(k)
                        write_i([t['id'],path,name,k,row[j],rr[j],tt[j],ms[row.argmin()],row.min()])
                for j in np.argsort(worst,kind='stable'):
                    col=np.array(rs)[:,j]
                    write_a([path,name,ms[j],len(items),len(ms),worst[j],r[j],ties[j],worst[j]/best if 0<best<math.inf else None,*quant(col),np.mean(col<=math.ceil(.1*len(ms))),int((x[:,j]>.01).sum())])
                if i==4:lines.append(f'A {path} max over inputs and schemes: selected rank {r[ms.index(pick)]}/{len(ms)}, first seven rank {r[ms.index(first)]}/{len(ms)}, empirical best {ms[worst.argmin()]}')
            else:
                for m in sorted(set(dims)):
                    y=x[dims==m]
                    for j,k in enumerate(ms):
                        a=y[:,j]
                        write_b([m,path,name,k,len(a),quant(a)[1],a.max(),int((a>.01).sum()),int((~np.isfinite(a)).sum()),*reductions(a,y[:,0]),*reductions(a,y[:,ms.index(first)])])
for f in files:f.close()
if mode=='full':assert (total,rounds)==(155648,8960)
if mode in ('smoke','cpu') and bad:raise RuntimeError('Nonfinite output in preflight')
if mode!='full':lines.append('TEST ONLY. Exclude from scientific analysis.')
lines.append('Validation passed. Nonfinite outputs count as failures. Rank 1 = smallest sampled maximum.')
print(*lines,sep='\n')
(out/'status.txt').write_text('\n'.join(lines)+'\n')
if mode in ('cpu','full'):
    target=Path('results.tar.gz' if mode=='full' else 'TEST_CPU.tar.gz')
    tmp=target.with_suffix('.part')
    with tarfile.open(tmp,'w:gz') as z:
        for f in FILES:z.add(f,arcname='source/'+f)
        for f in sorted(root.rglob('*')):
            if f.is_file() and f.suffix in ('.json','.csv','.txt','.log'):z.add(f,arcname='results/'+str(f.relative_to(root)))
    with tarfile.open(tmp,'r:gz') as z:
        for f in z:
            if f.isfile():assert len(z.extractfile(f).read())==f.size
    tmp.replace(target)
    print('Validated archive:',target,'SHA256',hashlib.sha256(target.read_bytes()).hexdigest())
