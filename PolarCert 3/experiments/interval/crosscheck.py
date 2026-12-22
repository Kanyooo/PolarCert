"""Check the main 3072 case without pooling and with a denser 1D grid."""
import csv
from pathlib import Path
import cert as c
base=c.spectral
def separate_columns(pr,a,b,J,K,pool):
    return base(pr,a,b,J,K,pool=1)
if __name__=='__main__':
    c.spectral=separate_columns
    with Path(__file__).with_name('crosscheck.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['max_m','mask','scheme','method','J','K','pool','bound'])
        for name in c.NAMES:
            for mode in [0,2]:
                mask='111110110000'
                s=c.complete(name,('0.375','0.75'),c.up(c.np.sqrt(3072.0)),mask,1024,32768,mode)[-1]
                w.writerow([3072,mask,name,'joint' if mode else 'separate',1024,32768,1,s]);f.flush()
                print(name,mode,s,flush=True)
                if mode==2:assert s < .01
