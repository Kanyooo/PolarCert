"""Enumerate all first-block write policies using outward fixed-point certificates.

Usage: OPENBLAS_NUM_THREADS=1 python config_sweep.py --workers 2
The released rational_model computes signed transfers exactly. Repeated
eigenvalues only duplicate identical optimization coordinates; Frobenius
trajectory norms and the subnormal allowances use the full dimension.
"""
import argparse
import csv
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from pathlib import Path
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parents[1] / 'polynomials'
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'certificate')]
from coefficients import PS2_55, PS2_64, PS3_55, PS3_64
from verified import rational_model, sqrt_bounds


CIRCUITS = {'PS2-55': PS2_55, 'PS2-64': PS2_64, 'PS3-55': PS3_55, 'PS3-64': PS3_64}
UNIT = 1 << 96
METHODS = ('norm', 'output_only', 'stepwise')
NORM_TOLERANCES = (F(1,1000), F(1,100), F(1,10))


def ceiling(n, d):
    return -(-n // d)


def fixed(x):
    x = F(x) * UNIT
    assert x >= 0
    return ceiling(x.numerator, x.denominator)


def sqrt_up(value):
    root = math.isqrt(value)
    return root + int(root*root < value)


def product(a, b):
    return ceiling(a*b, UNIT)


class Gain:
    """Certified upper gain for Frobenius balls using positive integer weights."""
    def __init__(self, kernel_squared):
        self.rows = [[fixed(value) for value in row] for row in kernel_squared]
        self.a = np.array(self.rows, dtype=float) / float(UNIT)
        self.active = np.flatnonzero(np.any(self.a>0,axis=1))
        self.row_max = [sqrt_up(max(row)*UNIT) for row in self.rows]

    def __call__(self, budgets):
        active = [int(i) for i in self.active if budgets[i]]
        if not active:
            return 0
        elementary = sum(product(budgets[i], self.row_max[i]) for i in active)
        if len(active) == 1:
            return elementary
        # Approximate an extremizing spectral mixture; no floating-point
        # calculation in this block is used as a certified magnitude.
        bs = np.array([budgets[i] for i in active],dtype=float)
        bs /= np.max(bs)
        a = self.a[active]
        p = np.ones(a.shape[1]) / a.shape[1]
        for _ in range(40):
            s = np.sqrt(np.maximum(a @ p, 1e-280))
            weights = bs * s
            derivatives = (bs / s) @ a
            max_gradient = np.max(derivatives)
            if max_gradient <= 1.00001*np.sum(weights):
                break
            p *= np.maximum(derivatives / max_gradient, 1e-10)
            p /= np.sum(p)
        proposal = bs * np.sqrt(np.maximum(a @ p,1e-280))
        proposal /= sum(proposal)
        alphas = [max(1, round(a*(1<<42))) for a in proposal]
        # alpha_j = alphas[j]/sum(alphas) exactly. Integer ceilings bound
        # every positive summand in max_q sum_j b_j^2 K_jq^2/alpha_j.
        accum = [0]*a.shape[1]
        for i,den in zip(active,alphas):
            b2 = budgets[i]**2
            accum = [u+ceiling(z*b2,den) for u,z in zip(accum,self.rows[i])]
        certified = sqrt_up(ceiling(max(accum)*sum(alphas), UNIT))
        return min(elementary,certified)


def spectrum(den, d, family):
    lam = []
    for i in range(d):
        t = F(i,d-1)
        if family == 'endpoint_cluster':
            t = 4*t**3 if t<=F(1,2) else 1-4*(1-t)**3
        lam.append((1+(den-2)*t)/den)
    return lam


def write_budget(norm,n,single):
    if norm>UNIT*((2**24-1)*2**104 if single else 65504):
        return None
    return ceiling(norm,(1<<24) if single else (1<<11)) + ceiling(n*UNIT,(1<<150) if single else (1<<25))


def run_group(group):
    circuit,den,d,family = group
    lam=spectrum(den,d,family)
    steps = CIRCUITS[circuit][0][1]
    model=rational_model(lam,steps)
    prefix=[Gain(rows[:-1]) for rows in model['prefixes']]
    output=Gain(model['K2'])
    final_factor=fixed(sqrt_bounds(max(lam))[1])
    rows=[]
    for n in (16,256,4096,16384):
        assert n%d==0 and math.isqrt(n)**2==n
        multiplicity=n//d
        factor=sqrt_bounds(F(multiplicity))[1]
        gram=fixed(sqrt_bounds(sum(x*x for x in lam)*multiplicity)[1])
        traj=[(fixed(M),fixed(V*factor)) for M,V in model['traj']]
        # Each state holds local effective source budgets plus each buffer's
        # accumulated radius. Traverse common prefixes only once per method.
        cases=[]
        for high in (False,True):
            g=write_budget(gram,n,high)
            initial=([g],{0:g})
            cases.append((int(high),initial,initial))
        for t,(dest,i,r,aa,bb,_) in enumerate(steps,1):
            M,V=traj[t-1]
            a=fixed(abs(F(aa))); b=fixed(abs(F(bb)))
            cases_next=[]
            for mask,coarse,refined in cases:
                precomputed=[]
                for state,use_pairs in [(coarse,False),(refined,True)]:
                    if state is None:
                        precomputed.append(None)
                        continue
                    v,radii=state
                    q=product(a,product(radii[i],radii[i]))
                    linear=(prefix[t-1](v) if use_pairs else
                            product(2*a,product(M,radii[i]))+product(b,radii[r]))
                    precomputed.append((q,q+linear))
                for high in (False,True):
                    new=[]
                    for state,local in zip((coarse,refined),precomputed):
                        if state is None:
                            new.append(None)
                            continue
                        q,pre=local
                        e=write_budget(V+pre,n,high)
                        if e is None:
                            new.append(None)
                            continue
                        v,radii=state
                        new.append((v+[q+e],{**radii,dest:pre+e}))
                    cases_next.append((mask|(int(high)<<t),*new))
            cases=cases_next
        for mask,c,p in cases:
            v=(None if c is None else product(c[1][steps[-1][0]],final_factor),
               None if c is None else output(c[0]),
               None if p is None else output(p[0]))
            rows.append((circuit,den,family,n,d,mask,mask.bit_count(),*v))
    return rows


def write_csv(name,headers,rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.writer(f); w.writerow(headers); w.writerows(rows)


def summarize(rows):
    from collections import defaultdict
    groups=defaultdict(list)
    for row in rows:
        groups[row[:5]].append(row)
    for key,cases in sorted(groups.items()):
        for tau in NORM_TOLERANCES:
            threshold=tau*math.isqrt(key[3])*UNIT
            minima=[]
            counts=[]
            for j in range(3):
                passing=[row for row in cases if row[7+j] is not None and row[7+j]<=threshold]
                minima.append(min((row[6] for row in passing),default=None))
                counts.append(len(passing))
            yield (*key,str(tau),len(cases),*minima,*counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    start=monotonic()
    groups=[(name,den,d,f) for d in (2,4,16) for den in (16,4096)
            for f in (['uniform'] if d==2 else ['uniform','endpoint_cluster']) for name in CIRCUITS]
    records=[]
    with ProcessPoolExecutor(max_workers=min(args.workers,3)) as pool:
        for group,chunk in zip(groups,pool.map(run_group,groups)):
            records.extend(chunk)
            print(group,round(monotonic()-start,1),flush=True)
    keys=['circuit','endpoint_denominator','family','m','d']
    write_csv('config_bounds.csv',keys+['fp32_bitmask','fp32_writes']+[m+'_absolute_upper_times_2pow96' for m in METHODS],records)
    write_csv('summary.csv',keys+['normalized_tol','configurations']+['min_'+m for m in METHODS]+['pass_'+m for m in METHODS],summarize(records))
