"""Exact diagonal witnesses for both polynomial blocks.
The binary64 coefficients are treated as exact dyadic numbers.

A base case of size m has X=diag(x,z,...,z) and E_t=e_t*diag(1,0,...,0).
Indices t=0,...,11 are chronological and include both Gram stores.
To lift to a multiple M of m, repeat X and all E_t in M/m diagonal blocks.
All stores and products preserve this block structure. Both sides of each
norm budget and the unnormalized error are multiplied by sqrt(M/m).
Consequently the normalized error is unchanged.
"""
from fractions import Fraction as F
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import coefficients

# circuit, m, x, z, perturbations (store : e_t)
# Each literal fraction is dyadic and is represented exactly in binary64.
COMMON = [
    ('PS3_64',16,635/1024,768/1024,{0:17/16384}),
    ('PS3_55',16,187/256,184/256,{1:1/2048}),
    ('PS3_55',16,189/256,128/256,{2:13/2048}),
    ('PS3_64',64,145/256,145/256,{3:-15/1024}),
    ('PS3_64',512,341/512,347/512,{4:-71/4096}),
    ('PS2_55',2048,287/512,370/512,{6:-157/16384}),
]
JOINT = ('PS2_55',2048,143/256,185/256,{5:-20/1024,7:43/1024,8:6/1024,9:24/1024})
SINGLE = ('PS2_55',16384,143/256,185/256,{7:61/512})

def require(cond):
    if not cond:
        raise ValueError('Invalid witness')

def check(name,m,x,z,err):
    require(F(1,2)<=x<=F(3,4) and F(1,2)<=z<=F(3,4))
    require(all(0<=t<12 and e!=0 for t,e in err.items()))
    circuit=getattr(coefficients,name)
    # Each triple tracks one disturbed coordinate, one bulk coordinate,
    # and the unperturbed reference value of the first coordinate.
    X=(F(x),F(z),F(x))
    t=0
    def store(B):
        nonlocal t
        a,b,c=B
        e=F(err.get(t,0))
        # Relative part only: ||E_t||_F <= 2^-11 ||B||_F.
        require((2048*e)**2<=a*a+(m-1)*b*b)
        require(max(abs(a),abs(b),abs(c),abs(a+e))<=65504)
        t+=1
        return a+e,b,c
    for residual,steps in circuit:
        require(residual==0)
        V={0:store(tuple(v*v for v in X))}
        for k,i,j,a,b,c in steps:
            V[k]=store(tuple(F(a)*u*u+F(b)*v+F(c)
                             for u,v in zip(V[i],V[j])))
        X=tuple(u*v for u,v in zip(V[k],X))
    require(t==12)
    e2=(X[0]-X[2])**2/m
    require(10000*e2>1)
    # Truncate for printing only. The test above is exact.
    val=math.isqrt((10**24*e2.numerator)//e2.denominator)
    print(f'{name}  m={m:5}  FP16 support={str(tuple(err)):18}  normalized error >= 0.{val:012d}')
    return val

def prove(M,last):
    supports=[]
    for witness in COMMON+[last]:
        _,m,_,_,err=witness
        require(M%m==0)
        supports.append(sum(1<<t for t in err))
    # A mask bit equal to one denotes FP32. To survive a witness,
    # a mask must use FP32 at one or more of its nonzero perturbations.
    left=[k for k in range(4096) if all(k&s for s in supports)]
    count=min(bin(k).count('1') for k in left)
    require(count==7)
    require(int('111110110000'[::-1],2) in left)
    print(f'M={M}, excluded {4096-len(left)}/4096, minimum surviving FP32 count={count}')
    print('Surviving seven-store layouts:',*[f'{k:012b}'[::-1] for k in left if bin(k).count('1')==7])

if __name__=='__main__':
    for row in COMMON+[JOINT,SINGLE]:
        check(*row)
    prove(2048,JOINT)
    prove(16384,SINGLE)
