import csv, hashlib, itertools, json, os
from pathlib import Path

if not __debug__:raise RuntimeError('Enable Python assertions')
FILES=['plan.py','launch.py','bench.py','coefficients.py','worker.py','report.py','run.sh','cases.csv','masks_A.csv','masks_B.csv','UPSTREAM_LICENSE.txt']
def fingerprint():
    return {f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in FILES}
def readfile(name):
    with open(name,newline='') as f:return list(csv.DictReader(f))
def put(p,data):
    tmp=p.with_suffix('.part')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    tmp.replace(p)
def load(p):return json.loads(p.read_text())
schemes=('PS2-55','PS2-64','PS3-55','PS3-64')
pick='111110110000'
first='111111100000'
masks={k:[t['mask'] for t in readfile('masks_'+k+'.csv')] for k in 'AB'}
assert masks['A']==[''.join(str(int(i in c)) for i in range(12)) for c in itertools.combinations(range(12),7)]
assert masks['B']==['0'*12,'111110100000',first,pick,'111111110000','111111111101','1'*12]
def jobs(mode,count):
    cases=[]
    for a in readfile('cases.csv'):
        t=dict(id=a['case_id'],stage=a['stage'],family=a['family'],**{k:int(a[k]) for k in ['m','n','seed','gpu_hint']})
        t['rank']=t.pop('gpu_hint')%count
        cases.append(t)
    assert len(set(t['id'] for t in cases))==88
    assert {(t['stage'],t['m'],t['n'],t['family'],t['seed']) for t in cases}=={(k,m,w*m,f,s) for k,orders,num in [('A',[256,512,1024],1),('B',[2048,3072,3584,4096],2)] for m in orders for w in [1,2] for f in ['uniform','geometric','edge','bimodal'] for s in range(100,100+num)}
    if mode in ('cpu','smoke'):
        cases=[dict(id=f'{k}{i:03d}',stage=k,family='uniform',m=m,n=m*2,seed=100,rank=i) for i in range(count) for k,m in [('A',56),('B',64)]]
    return cases
def choices(mode,t):
    a=masks[t['stage']]
    if mode=='smoke' and t['stage']=='A':
        return [pick,first]+[x for x in a[::25] if x not in (pick,first)][:30]
    return a
def timed(t):return t['stage']=='B' and t['seed']==100
def repetitions(mode):return 10 if mode=='full' else 2
