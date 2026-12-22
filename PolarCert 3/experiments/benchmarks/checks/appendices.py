"""Exact dyadic example and supplementary tables. Standard library only."""
import csv,struct,math
from pathlib import Path
from fractions import Fraction as F
root=Path(__file__).resolve().parents[1]
def read(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
def write(name,fields,rows):
    with (root/'tables'/name).open('w',newline='') as f:
        w=csv.writer(f);w.writerow(fields.split());w.writerows(rows)
def mul(A,B):return [[sum(A[i][k]*B[k][j] for k in range(2)) for j in range(2)] for i in range(2)]
def add(A,B,a=1,b=-1):return [[a*x+b*y for x,y in zip(r,s)] for r,s in zip(A,B)]
def dot(A,B):return sum(x*y for r,s in zip(A,B) for x,y in zip(r,s))
out=[]
for n in (64,128):
    X=[[F(60,n),F(1,n)],[F(1,n),F(61,n)]]
    G=mul(X,X)
    GL=[[F(struct.unpack('e',struct.pack('e',v))[0]) for v in row] for row in G]
    E=add(GL,G)
    W=mul(E,X);H=mul(add(mul(GL,GL),mul(G,G)),X)
    D=add(H,W,3,-10)
    rho=dot(H,W)/dot(W,W)
    assert dot(D,D)<9*dot(H,H) if n==64 else dot(D,D)>9*dot(H,H)
    assert 9*dot(H,H)-dot(D,D)==60*dot(W,W)*(rho-F(5,3))
    out.append([n,str(rho),float(rho),math.sqrt(dot(D,D)/128),3*math.sqrt(dot(H,H)/128)])
write('C1.csv','denominator rho_exact rho both_low linear_exact',out)
M=read('tables/minima.csv');C=read('tables/classification.csv')
def counts(m):
    a=[int(x['stepwise_qc'])-int(x['lower_bound']) for x in M if int(x['m'])==m]
    b=[x for x in C if int(x['m'])==m]
    ok=sum(int(x['stepwise_qc']) for x in b);bad=sum(int(x['excluded']) for x in b)
    return [m,ok,bad,len(b)-ok-bad,a.count(0),a.count(1),sum(v>=2 for v in a)]
write('D3.csv','m certified excluded unresolved gap0 gap1 larger',[counts(m) for m in (16,256,4096,16384)])
