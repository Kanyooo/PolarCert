"""Additional representative runs from prescribed spectrum, including shared transfer construction."""
import sys,subprocess,csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
def measure(n,m):
    from core import generate, compute, resource, time, gc, path, np
    def hwm():return resource.getrusage(0).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
    # Warm up the solver before measuring setup and solution time.
    z=generate(2,'PS3-64','uniform16')
    compute(z,m);del z;gc.collect()
    base=hwm()
    for trial in range(3):
        gc.collect();a=time.perf_counter_ns()
        z=generate(n,'PS3-64','uniform16')
        b=time.perf_counter_ns()
        res=compute(z,m)
        c=time.perf_counter_ns()
        peak=hwm()
        assert res['passed']
        print(json.dumps(dict(n=n,method=m,rep=trial,setup_ms=(b-a)*1e-6,solve_ms=(c-b)*1e-6,total_ms=(c-a)*1e-6,before_mib=base,peak_mib=peak,gap=res['gap'])),flush=True)
        del z
def run():
    with open(D/'inclusive.csv','w') as f:
        w=None
        for n in (32,64,128,256,512):
            for m in ['socp','exchange']+(['blocks'] if n<=128 else []):
                data=subprocess.check_output([sys.executable,'-B',__file__,str(n),m],text=True)
                rr=[json.loads(a) for a in data.splitlines()]
                if w is None:w=csv.DictWriter(f,fieldnames=rr[0]);w.writeheader()
                w.writerows(rr);f.flush();print(n,m,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:measure(int(sys.argv[1]),sys.argv[2])
    else:run()
