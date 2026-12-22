"""Run the original SDP at order 32 and the multiplicative update at order 256."""
import json,subprocess,sys,time,os
from pathlib import Path
D=Path(__file__).resolve().parent
import psutil
def go(n,k,reps):
    if psutil.virtual_memory().available < 2400*2**20 and k=='original':
        print('skip, low memory headroom',flush=True);return
    with open(D/'run.log','a') as log:
        p=subprocess.Popen([sys.executable,'-B',str(D/'worker.py'),str(n),k,'1e-6',str(reps)],stdout=log,stderr=subprocess.STDOUT)
        proc=psutil.Process(p.pid)
        while p.poll() is None:
            try:
                if proc.memory_info().rss>1450*2**20:
                    p.terminate()
                    print('stopped benchmark due to memory',n,k,flush=True)
                    break
            except psutil.Error:pass
            time.sleep(.09)
        code=p.wait()
    print(n,k,code,flush=True)
if __name__=='__main__':
    go(32,'original',3)
    go(256,'mw',3)
