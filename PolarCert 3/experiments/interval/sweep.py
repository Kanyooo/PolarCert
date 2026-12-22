"""Unpooled outward upper bounds for the seven-store mask at several sizes."""
from crosscheck import *
if __name__=='__main__':
    c.spectral=separate_columns
    mask='111110110000'
    with Path(__file__).with_name('sweep.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['max_m','mask','J','K','pool','method',*c.NAMES,'worst_upper'])
        for m in [2048,2560,3072,3584,4096,8192,16384]:
            for mode in [0,2]:
                vals=c.case(('0.375','0.75'),m,mask,512,32768,mode)[:,-1]
                w.writerow([m,mask,512,32768,1,'joint' if mode else 'separate',*vals,max(vals)])
                f.flush()
                print(m,mode,*c.np.round(vals,8),flush=True)
