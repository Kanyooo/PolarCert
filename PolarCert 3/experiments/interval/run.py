"""Run from this directory with Python 3.11+ and NumPy, without -O."""
import csv, sys, subprocess
from pathlib import Path
from cert import case, NAMES
ROOT=Path(__file__).resolve().parent
def check(key,band,M,mask,J,mode):
    rows=case(band,M,mask,J,prec=mode)
    upper=max(rows[:,-1])
    print(key,band,M,mask,J,'joint' if mode else 'separate',float(upper),flush=True)
    return [key,*band,M,mask,mask.count('1'),J,'joint' if mode else 'separate',*rows[:,-1],upper,'pass' if upper<=.01 else 'unresolved']
def table():
    for M in (2048,3072,16384):
        yield check('original',('0','1'),M,'111111111101',512,2)
        band=('0.375','0.75')
        if M!=3072:
            mask='111110110000' if M==2048 else '111111110000'
            for mode in [0,2]:yield check('band',band,M,mask,512,mode)
        else:
            for mask in ['111110110000','111111100000','111110101000','111110100100','111111110000']:
                for mode in [0,2]:yield check('band',band,M,mask,1024,mode)
if __name__=='__main__':
    if not __debug__:raise ValueError('Assertions must be enabled')
    for fn in ['lower/check_3_8.py','lower/original.py']:
        subprocess.run([sys.executable,'-B',str(ROOT/fn)],check=True)
    with (ROOT/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['class','sigma_min','sigma_max','max_m','mask','n_fp32','mesh_J','method',*NAMES,'worst_upper','certificate'])
        for row in table():
            w.writerow(row);f.flush()
