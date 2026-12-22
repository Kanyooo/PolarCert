"""Serial, isolated OS processes. Give each method/size the same number of test cases."""
import json,subprocess,sys,time,os
from pathlib import Path
D=Path(__file__).resolve().parent
def main():
    primary=[(n,k) for n in [2,4,8,16,32,64,128,256,512]
          for k in ('exchange','socp','blocks','original','mw')
          if (k!='original' or n<=16) and (k!='blocks' or n<=128)
          and (k!='mw' or n<=128)]
    for n,k in primary:
        tol=1e-6
        tab=D/'raw'/f'{k}_{n}_{tol}.csv'
        if tab.exists() and len(tab.read_text().splitlines())==25:continue
        start=time.perf_counter()
        with open(D/'run.log','a') as log:
            ret=subprocess.run([sys.executable,'-B',str(D/'worker.py'),str(n),k,str(tol),'3'],stdout=log,stderr=subprocess.STDOUT)
        print(n,k,ret.returncode,round(time.perf_counter()-start,2),flush=True)
        if ret.returncode!=0:break
if __name__=='__main__':main()
