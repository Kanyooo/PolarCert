from core import *
def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(2**20 if sys.platform=='darwin' else 1024)
def run(n,kind,tol=1e-6,reps=3):
    proc=psutil.Process()
    name,mode=CASES[0]
    z=np.load(path(n,name,mode));gc.collect()
    rss=proc.memory_info().rss/2**20;pk=peak()
    cold=compute(z,kind,tol)
    top=peak()
    print('cold',n,kind,'rss',round(rss,2),round(pk,2),round(top,2),'time',round(cold['wall_ms'],4),'gap',cold['gap'],cold['status'],flush=True)
    mem=dict(n=n,channels=n*(n+1)//2,method=kind,tol=tol,case=name+'_'+mode,input_mib=z.nbytes/2**20,
             before_rss_mib=rss,before_hwm_mib=pk,peak_rss_mib=top,increase_mib=max(0.,top-pk),**cold)
    key=f'{kind}_{n}_{tol}'
    (OUT/(key+'.json')).write_text(json.dumps(mem,indent=2)+'\n')
    if reps==0:return
    del z
    alltimes=[];gaps=[];passed=0
    with open(OUT/(key+'.csv'),'w') as f:
        w=csv.writer(f);w.writerow(['method','n','channels','circuit','profile','rep','tol',*cold.keys()])
        for name,mode in CASES:
            z=np.load(path(n,name,mode))
            for rep in range(reps):
                res=compute(z,kind,tol)
                w.writerow([kind,n,n*(n+1)//2,name,mode,rep,tol,*res.values()]);f.flush()
                alltimes.append(res['wall_ms']);gaps.append(res['gap']);passed+=res['passed']
            del z
    print(n,kind,passed,len(alltimes),round(statistics.median(alltimes),4),max(gaps),flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],float(sys.argv[3]),int(sys.argv[4]))
