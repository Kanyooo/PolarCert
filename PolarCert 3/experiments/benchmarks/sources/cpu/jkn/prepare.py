from core import *
with open(D/'prep.csv','w') as f:
    w=csv.writer(f);w.writerow(['n','circuit','profile','shared_input_ms','relative_enclosure_width'])
    for n in [2,4,8,16,32,64,128,256,512]:
        for name,profile in CASES:
            before=time.perf_counter_ns()
            z=generate(n,name,profile)
            ms=(time.perf_counter_ns()-before)*1e-6
            width=np.max(z[1]-z[0])/np.max(z[1])
            w.writerow([n,name,profile,ms,width]);f.flush()
            np.save(path(n,name,profile),z)
            del z
        print(n,'done',round(ms,2),width,flush=True)
