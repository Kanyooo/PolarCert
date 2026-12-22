"""Compute the intermediate radii for prescribed spectra."""
import os
for key in ('VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import csv, gc, json, math, platform, sys, tracemalloc
from fractions import Fraction as F
from pathlib import Path
from time import process_time_ns, perf_counter_ns
from statistics import median

HERE=Path(__file__).resolve().parent
CONFIG=HERE.parents[1]/'grid'/'configs'
sys.path.insert(0,str(CONFIG))
from config_sweep import (CIRCUITS, Gain, UNIT, spectrum, rational_model, write_budget,
                          sqrt_bounds, product, sqrt_up, fixed, np)

METHODS=['norm','output_only','stage_separate','stage_joint']
SIZES=(16,256,4096,16384)
GROUPS=[(c,den,d,f) for d in (2,4,16) for den in (16,4096)
        for f in (['uniform'] if d==2 else ['uniform','endpoint_cluster']) for c in CIRCUITS]
LAM={(den,d,f):spectrum(den,d,f) for c,den,d,f in GROUPS}

class Separate:
    def __init__(self,rows):
        self.gains=[sqrt_up(fixed(max(row))*UNIT) for row in rows]
    def __call__(self,budgets):
        return sum(product(x,y) for x,y in zip(budgets,self.gains))

def prepare(method,group):
    c,de,d,f=group
    lam=LAM[de,d,f]
    steps=CIRCUITS[c][0][1]
    if method=='norm':
        # Same rational trajectories without forming any pair tables.
        beta={0:lam}
        traj=[]
        for w,i,r,aa,bb,cc in steps:
            a,b,z=map(F,(aa,bb,cc))
            v=[a*x*x+b*y+z for x,y in zip(beta[i],beta[r])]
            traj.append((max(map(abs,beta[i])),sqrt_bounds(sum(x*x for x in v))[1]))
            beta[w]=v
        prefix=[None]*len(steps)
        output=None
        scale=fixed(sqrt_bounds(max(lam))[1])
    else:
        model=rational_model(lam,steps)
        traj=model['traj']
        factory=Separate if method=='stage_separate' else Gain
        prefix=([None]*len(steps) if method=='output_only' else
                [factory(x[:-1]) for x in model['prefixes']])
        output=factory(model['K2'])
        scale=None
    gram2=sum(x*x for x in lam)
    cases=[]
    for n in SIZES:
        factor=sqrt_bounds(F(n//d))[1]
        gram=fixed(sqrt_bounds(gram2*(n//d))[1])
        prog=[(w,i,r,fixed(abs(F(a))),fixed(abs(F(b))),fixed(M),fixed(V*factor),p)
              for (w,i,r,a,b,_),(M,V),p in zip(steps,traj,prefix)]
        cases.append((n,gram,prog,scale,output))
    return cases

def enumerate_case(n,gram,prog,scale,output):
    # Traverse the binary tree once, sharing each parent across write choices.
    states=[]
    for high in (False,True):
        e=write_budget(gram,n,high)
        states.append((int(high),[e] if output else None,{0:e}))
    for t,(w,i,r,a,b,M,V,prefix) in enumerate(prog,1):
        new=[]
        for mask,v,rad in states:
            q=product(a,product(rad[i],rad[i]))
            lin=prefix(v) if prefix else product(2*a,product(M,rad[i]))+product(b,rad[r])
            pre=q+lin
            for high in (False,True):
                e=write_budget(V+pre,n,high)
                if e is not None:
                    new.append((mask|(int(high)<<t),v+[q+e] if output else None,{**rad,w:pre+e}))
        states=new
    bounds=[None]*(2<<len(prog))
    passes=0
    cutoff=math.isqrt(n)*UNIT
    for mask,v,rad in states:
        x=output(v) if output else product(rad[w],scale)
        bounds[mask]=x
        passes+=100*x<=cutoff
    return bounds,passes

def reference():
    ref={}
    with (CONFIG/'config_bounds.csv').open() as inp:
        rows=csv.reader(inp)
        next(rows)
        for c,de,f,n,d,m,w,a,o,b in rows:
            key=(c,int(de),int(d),f),int(n),int(m)
            assert key not in ref and int(w)==int(m).bit_count()
            ref[key]=tuple(int(z) if z else None for z in (a,o,b))
    assert len(ref)==15360
    with (HERE.parent/'section5_summary.csv').open() as inp:
        return ref,{r['circuit']:r for r in csv.DictReader(inp)}

def timed(func,*args):
    start=perf_counter_ns()
    cpu=process_time_ns()
    result=func(*args)
    return result,process_time_ns()-cpu,perf_counter_ns()-start

def trial(method,rep,position,ref,counts,writer):
    total={c:0 for c in CIRCUITS}
    sums=[0]*4
    shape=0
    for group in GROUPS:
        cases,pc,pw=timed(prepare,method,group)
        sums[0]+=pc
        sums[1]+=pw
        for j,case in enumerate(cases):
            (values,passed),ec,ew=timed(enumerate_case,*case)
            n=case[0]
            shape+=len(values)
            total[group[0]]+=passed
            if method!='stage_separate':
                idx={'norm':0,'output_only':1,'stage_joint':2}[method]
                for mask,x in enumerate(values):
                    target=ref[group,n,mask][idx]
                    assert target==x,(group,n,mask,target,x)
            sums[2]+=ec
            sums[3]+=ew
            writer.writerow((rep,position,method,*group,n,len(values),passed,
                             pc if j==0 else '',pw if j==0 else '',ec,ew))
            del values
        del case,cases
    assert shape==15360 and all(v==int(counts[c][method]) for c,v in total.items())
    print(rep,method,sum(total.values()),[round(t*1e-9,5) for t in sums],flush=True)
    return sums

def memory(method):
    # Separate untimed trial, one maximal-support six-step group.
    group=('PS3-64',4096,16,'endpoint_cluster')
    gc.collect()
    tracemalloc.start()
    cases=prepare(method,group)
    retained,peak=tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    values=enumerate_case(*cases[-1])
    _,enumpeak=tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dict(prep_peak_bytes=peak,plan_bytes=retained,enum_peak_incl_plan_bytes=enumpeak)

def main():
    ref,counts=reference()
    print(platform.machine(),platform.python_version(),np.__version__,flush=True)
    for method in METHODS:
        for case in prepare(method,GROUPS[-1]):
            enumerate_case(*case)
    results={m:[] for m in METHODS}
    with (HERE/'times.csv').open('w',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(['rep','position','method','circuit','den','d','family','m','layouts',
                         'certified','group_prep_cpu_ns','group_prep_wall_ns','enum_cpu_ns','enum_wall_ns'])
        for rep in range(len(METHODS)):
            for pos,method in enumerate(METHODS[rep:]+METHODS[:rep]):
                gc.collect()
                times=trial(method,rep+1,pos+1,ref,counts,writer)
                results[method].append(times)
                out.flush()
    data=dict(machine=platform.machine(),macOS=platform.mac_ver()[0],
              python=platform.python_version(),numpy=np.__version__,methods={})
    for method,times in results.items():
        data['methods'][method]=dict(zip(('prep_cpu_s','prep_wall_s','enum_cpu_s','enum_wall_s'),
                                         [median(x)*1e-9 for x in zip(*times)]))
        data['methods'][method].update(memory(method))
    print(json.dumps(data,indent=2))
    (HERE/'report.json').write_text(json.dumps(data,indent=2)+'\n')

if __name__=='__main__':
    main()
