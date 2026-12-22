import sys, time, math, random, platform, os
from pathlib import Path
import torch, numpy as np
import bench as b
from plan import *

def distance(y,z):
    # Keep the FP64 reference on device. Tile only the temporary difference.
    norm=torch.zeros((),dtype=torch.float64,device=y.device)
    for u,v in zip(y.split(2048),z.split(2048)):
        norm.add_(torch.linalg.vector_norm(u.double()-v).square())
    x=(norm/y.shape[0]).sqrt().item()
    return x if math.isfinite(x) else None

def elapsed(x,prog,mask,dev,events):
    if dev.type=='cuda':
        start,end=events
        base=torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        start.record()
        y=b.evaluate(x,prog,mask,'native')
        end.record();end.synchronize()
        return start.elapsed_time(end),(torch.cuda.max_memory_allocated(dev)-base)/1048576
    start=time.perf_counter()
    y=b.evaluate(x,prog,mask,'native')
    return (time.perf_counter()-start)*1000,None

def measure(x,prog,ms,t,mode,dev,name):
    rng=random.Random(t['id']+name)
    events=[torch.cuda.Event(enable_timing=True) for _ in range(2)] if dev.type=='cuda' else []
    data={mask:[] for mask in ms}
    order=ms.copy()
    warm=3 if mode=='full' else 1
    for i in range(-warm,repetitions(mode)):
        rng.shuffle(order)
        for j,mask in enumerate(order):
            dt,peak=elapsed(x,prog,mask,dev,events)
            if i>=0:data[mask].append([dt,peak,j])
    return data

def run_case(root,t,mode,dev):
    out=root/'results'/(t['id']+'.json')
    cp=out.with_suffix('.checkpoint')
    ms=choices(mode,t)
    if out.exists():
        if load(out)['case']!=t:raise ValueError('case mismatch')
        return
    start=time.monotonic()
    x,meta=b.make(t,dev,mode in ('cpu','smoke'))
    obj=dict(case=t,input=meta,data={},timings={},wall_s=0.)
    if cp.exists():
        obj=load(cp)
        if obj['case']!=t or obj['input']['sha256']!=meta['sha256']:raise ValueError('checkpoint input mismatch')
    prior=obj['wall_s']
    def checkpoint():
        obj['wall_s']=prior+time.monotonic()-start
        put(cp,obj)
    for name,prog in b.PROGS.items():
        rows=obj['data'].setdefault(name,{})
        order=ms.copy()
        random.Random(t['id']+name).shuffle(order)
        if len(rows)<len(ms):
            ref=b.evaluate(x,prog,None,'ref')
            if not math.isfinite(torch.linalg.vector_norm(ref).item()):raise ValueError('nonfinite reference')
            for mask in order:
                if mask in rows:continue
                b.synchronize(dev)
                begin=time.monotonic()
                replay=b.evaluate(x,prog,mask,'replay')
                b.synchronize(dev)
                mid=time.monotonic()
                native=b.evaluate(x,prog,mask,'native')
                b.synchronize(dev)
                end=time.monotonic()
                rows[mask]=[distance(replay,ref),distance(native,ref),distance(replay,native),1000*(mid-begin),1000*(end-mid)]
                del native,replay
                if len(rows)%64==0 or t['stage']=='B':checkpoint()
            del ref
            checkpoint()
        if timed(t) and name not in obj['timings']:
            obj['timings'][name]=measure(x,prog,ms,t,mode,dev,name)
            checkpoint()
        print(t['id'],name,len(rows),'pairs',round(time.monotonic()-start,2),'s',flush=True)
    checkpoint();cp.replace(out)

@torch.inference_mode()
def main():
    root=Path(sys.argv[1]);rank=int(sys.argv[2])
    cfg=load(root/'configuration.json');mode=cfg['mode']
    if fingerprint()!=cfg['files']:raise RuntimeError('source mismatch')
    torch.set_num_threads(1)
    dev=torch.device('cpu' if mode=='cpu' else 'cuda:0')
    b.initialize(dev)
    assert b.NAMES==schemes and list(b.MASKS)==masks['B']
    env=dict(rank=rank,torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,python=platform.python_version(),device=str(dev))
    if dev.type=='cuda':
        p=torch.cuda.get_device_properties(dev)
        env.update(gpu=p.name,bytes=p.total_memory,sm=[p.major,p.minor])
        if mode=='full' and '4090' not in p.name:raise RuntimeError('Only 4090 for formal runs')
    ep=root/f'device{rank}.json'
    if ep.exists() and load(ep)!=env:raise RuntimeError('device mapping or environment changed')
    put(ep,env);print(env,flush=True)
    for m in [32,48,56]:
        x,_=b.make(b.task(m,2,'edge',100),dev,True)
        for prog in b.PROGS.values():
            ref=b.evaluate(x,prog,None,'ref')
            for path in ('replay','native'):
                e=distance(b.evaluate(x,prog,pick,path),ref)
                if e is None or e>.01:raise ArithmeticError((path,e))
    del x,ref
    for t in cfg['jobs']:
        if t['rank']==rank:run_case(root,t,mode,dev)
if __name__=='__main__':main()
