"""Check every strict counterexample using exact rational polynomials and state-dependent budgets.
Also check reuse of witnesses in lower-precision layouts as a separate analysis."""
import csv
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from paired_bounds import HERE, CONFIG, CIRCUITS, spectrum, Q, UNIT

def original_spectra(key):
    c,den,f,n,d=key
    ls=spectrum(int(den),int(d),f)
    s=[ls]
    table={0:ls}
    ops=CIRCUITS[c][0][1]
    for dst,i,r,a,b,e in ops:
        a,b,e=map(F,(a,b,e))
        v=[a*x**2+b*y+e for x,y in zip(table[i],table[r])]
        table[dst]=v
        s.append(v)
    energies=[sum(x*x for x in l)*(int(n)//int(d)) for l in s]
    return ls,s,energies,ops

def exact_check(mask,entry,stage):
    lams,s,energies,ops=stage
    k=int(entry[8]);lam=lams[k];n=int(entry[3])
    regs={}
    inj=entry[-1].split(',')
    for t,raw in enumerate(inj):
        if t:
            dst,i,r,a,b,c=ops[t-1]
            z=F(a)*regs[i]**2+F(b)*regs[r]+F(c)
        else:
            dst=0
            z=lam
        assert abs(z)<65504
        shift=24 if mask&(1<<t) else 11
        xi=F(int(raw),Q)
        assert (xi*(1<<shift))**2<=energies[t]-s[t][k]**2
        regs[dst]=z+xi
    d=abs(regs[dst]-s[-1][k])
    assert d>=F(int(entry[-2]),Q)
    assert lam*d*d*10000>n

def main():
    data=defaultdict(dict)
    with open(HERE/'paired_bounds.csv') as f:
        rows=csv.reader(f);next(rows)
        for entry in rows:
            data[tuple(entry[:5])][int(entry[5])]=entry
    with open(CONFIG/'config_bounds.csv') as f:
        a=csv.reader(f);next(a)
        for row in a:
            yes=row[9]!='' and int(row[9])*100<=math.isqrt(int(row[3]))*UNIT
            assert yes==(data[tuple(row[:5])][int(row[5])][7]=='certified')
    sums=Counter()
    with open(HERE/'crosscheck.csv','w') as f:
        writer=csv.writer(f)
        writer.writerow(['circuit','denominator','family','m','distinct','direct_exclusions','extra_exclusions_by_reuse','direct_lower_count','lower_count_with_reuse','certified_count','certified_mask'])
        for key,group in data.items():
            stage=original_spectra(key)
            assert all(abs(x)<65504 for r in stage[1] for x in r)
            assert set(group)==set(range(1<<(len(stage[3])+1)))
            bad={m for m,e in group.items() if e[7]=='excluded'}
            good={m for m,e in group.items() if e[7]=='certified'}
            reject=set()
            for m,e in group.items():
                donors=[b for b in bad if m&b==m]
                if not donors: continue
                donor=m if m in bad else min(donors)
                exact_check(m,group[donor],stage)
                reject.add(m)
            assert not good&reject
            lb=min(q.bit_count() for q in set(group)-bad)
            extended=min(q.bit_count() for q in set(group)-reject)
            ub,opt=min((q.bit_count(),q) for q in good)
            sums['exact_direct']+=len(bad)
            sums['exact_extra']+=len(reject-bad)
            sums['closed_direct']+=lb==ub
            sums['closed_with_reuse']+=extended==ub
            sums['gap_one_direct']+=lb+1==ub
            writer.writerow([*key,len(bad),len(reject-bad),lb,extended,ub,opt])
    print(sums)
if __name__=='__main__':main()
