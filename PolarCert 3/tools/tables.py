"""Recreate the numerical contents in the current article's table order."""
import csv
from fractions import Fraction
from pathlib import Path
import json
import math
import runpy
import sys


def read(p):
    with p.open(newline='', encoding='utf8') as f:
        return list(csv.DictReader(f))


def table_set(out, cpu, interval, gpu):
    out.mkdir(parents=True, exist_ok=True)
    def save(label, rows):
        rows = list(rows)
        assert rows, label
        with (out/(label+'.csv')).open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    ct = cpu/'tables'
    timing = read(cpu/'sources/cpu/jkn/results.csv')
    assert sum(int(r['converged']) for r in timing if r['method']=='exchange')==72
    rows = []
    for n in [2**j for j in range(1,10)]:
        row = {'m':n,'N':n*(n+1)//2}
        for k in ('original','blocks','socp','mw','exchange'):
            z = [r for r in timing if int(r['n'])==n and r['method']==k]
            row[k] = (z[0]['median_wall_ms'] or f"({z[0]['converged']}/8)") if z else ''
        rows.append(row)
    save('01',rows)
    save('02',read(ct/'inclusive.csv'))
    finite = read(ct/'finite.csv')
    assert [(r['certified'],r['min_proved']) for r in finite]==[
        ('569','4'),('843','4'),('2101','20'),('2164','23'),
        ('2221','32'),('2264','34'),('2378','37'),('2411','39')]
    assert len(read(ct/'classification.csv'))==15360
    save('03',finite)
    # Recheck each witness. Supports use chronological (left-to-right) bits.
    sys.path.insert(0,str(interval))
    narrow=runpy.run_path(str(interval/'lower/check_3_8.py'))
    wide=runpy.run_path(str(interval/'lower/original.py'))
    rows=[]; supports=[]
    for w in narrow['COMMON']+[narrow['JOINT'],narrow['SINGLE']]:
        method,m,x,z,e=w
        support=tuple(i+1 for i in e)
        v=narrow['check'](*w)
        supports.append(support)
        rows.append(dict(scheme=method.replace('_','-'),m=m,x=str(Fraction(x)),z=str(Fraction(z)),
                         positions=' '.join(map(str,support)),xi=' '.join(str(Fraction(y)) for y in e.values()),
                         lower=f'{v/1e12:.12f}'))
    save('D1',rows[:6])
    save('D1_extra',rows[6:])
    rows=[]; ws=[]
    for r in json.loads((interval/'lower/original.json').read_text()):
        v=wide['verify'](r)
        assert v==r['floor_e12']
        ws.append(tuple(int(i)+1 for i in r['errors']))
        rows.append(dict(positions=' '.join(map(str,ws[-1])),scheme=r['scheme'].replace('_','-'),
                         m=r['m'],lower=f'{v/1e12:.12f}'))
    save('D2',rows)
    def survivors(groups):
        return [m for m in (format(k,'012b') for k in range(4096))
                if all(any(m[i-1]=='1' for i in g) for g in groups)]
    comp=read(interval/'comparison.csv')
    cross=read(interval/'crosscheck.csv')
    sweep=read(interval/'sweep.csv')
    rows=[]
    for band,m,target in [('wide',3072,7704),('wide',16384,8033),('narrow',2048,8190),
                          ('narrow',3072,9178),('narrow',3584,9810),('narrow',16384,8704)]:
        if band=='wide' or m==16384:
            z=next(r for r in comp if int(r['max_m'])==m and r['method']=='joint'
                   and r['class']==('original' if band=='wide' else 'band'))
            mask,v=z['mask'],float(z['worst_upper'])
        elif m==3072:
            mask=cross[0]['mask']
            v=max(float(r['bound']) for r in cross if r['method']=='joint')
        else:
            z=next(r for r in sweep if r['method']=='joint' and int(r['max_m'])==m)
            mask,v=z['mask'],float(z['worst_upper'])
        left=survivors(ws if band=='wide' else supports[:8 if m==16384 else 7])
        assert mask in left and v<=.01 and math.ceil(v*1e6)==target
        rows.append(dict(interval='(0,1]' if band=='wide' else '[3/8,3/4]',M=m,mask=mask,
                         k_lower=min(x.count('1') for x in left),k_upper=mask.count('1'),
                         upper=v,upper_rounded_up=f'{target/1e6:.6f}'))
    assert [(r['k_lower'],r['k_upper']) for r in rows]==[(11,11)]*2+[(7,7)]*3+[(7,8)]
    save('04',rows)
    five={}
    for r in comp:
        if r['class']=='band' and r['max_m']=='3072':
            five.setdefault(r['mask'],dict(mask=r['mask'],k=r['n_fp32']))[r['method']]=r['worst_upper']
    assert len(five)==5
    save('05',five.values())
    save('SM1',read(ct/'C1.csv'))
    save('SM2',read(ct/'D3.csv'))
    save('SM3',cross)
    save('classification',read(ct/'classification.csv'))
    gpu_tables(save,gpu)


def gpu_tables(save,gpu):
    from statistics import median
    import gzip, itertools
    with gzip.open(gpu, 'rt') as f:
        records=json.load(f)
    schedule=read(gpu.parent.parent/'experiments/gpu4090/cases.csv')
    assert len(records['devices'])==3
    a=[''.join('1' if i in c else '0' for i in range(12)) for c in itertools.combinations(range(12),7)]
    b=[r['mask'] for r in read(gpu.parent.parent/'experiments/gpu4090/masks_B.csv')]
    target='111110110000'
    first='111111100000'
    groups={'A':{},'B':{}}
    hashes=set()
    cases={item['case']['id']:item for item in records['cases']}
    assert len(cases)==len(records['cases'])==len(schedule)==88
    for spec in schedule:
        item=cases[spec['case_id']]
        job=item['case']
        assert all(str(job[k])==spec[k] for k in ('stage','m','n','family','seed'))
        assert job['rank']==int(spec['gpu_hint'])
        meta=item['input']
        assert .375<=meta['sigma_min']<=meta['sigma_max']<=.75
        hashes.add(meta['sha256'])
        assert set(item['data'])=={'PS2-55','PS2-64','PS3-55','PS3-64'}
        for rec in item['data'].values():
            assert set(rec)==set(a if job['stage']=='A' else b)
            assert all(math.isfinite(x) and x>=0 for row in rec.values() for x in row[:2])
            groups[job['stage']].setdefault(job['m'],[]).append(rec)
    assert len(hashes)==88
    def pooled(d):
        return [(m,d[m]) for m in sorted(d)]+[('All',sum(d.values(),[]))]
    rank=[]
    for m,rows in pooled(groups['A']):
        assert len(rows)==(96 if m=='All' else 32)
        record={'m':m}
        for idx,path in enumerate(('replay','native')):
            peak={k:max(v[k][idx] for v in rows) for k in a}
            for label,k in [('first',first),('selected',target)]:
                record[path+'_'+label]=1+sum(x<peak[k] for x in peak.values())
        rank.append(record)
    save('SM4',rank)
    tab=[]
    for m,rows in pooled(groups['B']):
        assert len(rows)==(256 if m=='All' else 64)
        x=[r[first][1] for r in rows]
        y=[r[target][1] for r in rows]
        tab.append(dict(m=m,first_max=max(x),selected_max=max(y),wins=sum(v<u for u,v in zip(x,y)),
                        pairs=len(x),reduction_pct=median(100*(1-v/u) for u,v in zip(x,y))))
    save('06',tab)
    masks=[]
    for k in b:
        record=dict(mask=k,fp32=k.count('1'))
        for i,path in enumerate(('replay','native')):
            v=[r[k][i] for r in rows]
            record[path+'_median']=median(v)
            record[path+'_max']=max(v)
        masks.append(record)
    save('SM5',masks)
