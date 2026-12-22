"""Mixed-precision evaluation and synthetic input generation on the RTX 4090."""
import hashlib, math
import numpy as np
import torch
import coefficients

FAMS=('uniform','geometric','edge','bimodal')
NAMES=('PS2-55','PS2-64','PS3-55','PS3-64')
MASKS=('000000000000','111110100000','111111100000','111110110000',
       '111111110000','111111111101','111111111111')
PICK='111110110000'
D,S,H=torch.float64,torch.float32,torch.float16
PROGS={k:getattr(coefficients,k.replace('-','_')) for k in NAMES}
VER='4090-small-v1'
def task(m,w,f,s):
    n=m*w
    return dict(id=f'm{m:05d}_n{n:05d}_{f}_{s:03d}',m=m,n=n,family=f,seed=s)

def spectrum(m,fam,rng):
    # Strict interior. Absorb quantization using a posteriori Frobenius distance.
    lo,hi=13/32,23/32
    t=np.linspace(0.,1.,m)
    if fam=='uniform':y=lo+(hi-lo)*t
    elif fam=='geometric':y=lo*(hi/lo)**t
    elif fam=='edge':y=lo+(hi-lo)*np.sin(np.pi/2*t)**2
    elif fam=='bimodal':
        c=np.where(t<.5,.24,.76)
        y=lo+(hi-lo)*np.clip(c+rng.normal(0,.045,m),0.,1.)
        y[0],y[-1]=lo,hi
    else:raise ValueError(fam)
    return y[rng.permutation(m)]

def mix(x,rng):
    # Orthogonal sign/permutation mixing, followed by a Walsh transform.
    # For widths r * 2**s apply a Householder reflector of odd order r=3 or 7.
    h,w=x.shape; dev=x.device
    p=torch.from_numpy(rng.permutation(w)).to(dev)
    z=x.index_select(1,p)
    z.mul_(torch.from_numpy(rng.choice(np.array([-1.,1.]),w)).to(dev))
    k=1
    while w%(k*2)==0:
        t=z.view(h,-1,2,k)
        a,b=t[:,:,0],t[:,:,1]
        tmp=a.clone();a.add_(b); b.neg_().add_(tmp);del tmp
        k*=2
    if w//k in (3,7):
        r=w//k; t=z.view(h,r,k)
        t.sub_(t.sum(1,keepdim=True).mul_(2/r))
    else:assert w==k
    return z.mul_(k**-.5)
def make(t,dev,verify=False):
    m,n=t['m'],t['n']
    rng=np.random.default_rng([8127,m,n,FAMS.index(t['family']),t['seed']])
    v=spectrum(m,t['family'],rng)
    # Build a dense m by n matrix with the prescribed spectrum; shuffle left
    # and right bases independently. Avoid a large QR and a numerical SVD.
    diag=torch.diag(torch.from_numpy(v).to(dev))
    u=mix(diag,rng).T.contiguous();del diag
    if m<n:
        padded=torch.zeros((m,n),dtype=D,device=dev)
        padded[:,:m].copy_(u); u=padded;del padded
    x=mix(u,rng);del u
    # Break the repeated columns of a rectangular Walsh extension.
    x=mix(x,rng)
    z=x.half()
    diff=0.
    for a,b in zip(x.split(512),z.split(512)):
        diff+=torch.linalg.vector_norm(a-b.double()).item()**2
    dist=math.sqrt(diff)
    lower,upper=float(v.min())-dist-1e-8,float(v.max())+dist+1e-8
    if not (.375<=lower<=upper<=.75):raise RuntimeError((t,lower,upper))
    if verify:
        s=torch.linalg.svdvals(x)
        assert (s-torch.tensor(np.sort(v)[::-1].copy(),device=dev)).abs().max().item()<1e-9
        s=torch.linalg.svdvals(z.double())
        assert lower<=s[-1].item()<=s[0].item()<=upper
    del x
    dig=hashlib.sha256()
    for a in z.split(512): dig.update(memoryview(a.cpu().numpy()).cast('B'))
    return z,dict(sigma_min=lower,sigma_max=upper,quantization_norm=dist,sha256=dig.hexdigest())

def synchronize(dev):
    if dev.type=='cuda':torch.cuda.synchronize()

def initialize(dev):
    if dev.type=='cpu':return
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    if hasattr(torch.backends.cuda.matmul,'allow_fp16_accumulation'):
        torch.backends.cuda.matmul.allow_fp16_accumulation=False
    a=torch.zeros((64,64),device=dev,dtype=H)
    a[:,0]=1.;a[:,1]=2**-6
    if not (torch.mm(a,a.T,out_dtype=S)==(1.+2**-12)).all().item():
        raise RuntimeError('half-input single-output self-test failed')

def mm(a,b,native16):
    if not native16:return torch.mm(a,b)
    if a.is_cuda:return torch.mm(a.half(),b.half(),out_dtype=S)
    return torch.mm(a.half().float(),b.half().float())

def symmetric(y):
    # Copy the upper triangle. No extra quantization, no averaging.
    if y.size(0)<=4096:
        y.triu_()
        y.add_(y.T.tril(-1))
    else:
        w=1024
        for j in range(0,y.size(0),w):
            z=y[j:j+w,j:j+w]
            z.triu_();z.add_(z.T.tril(-1))
            if j:y[j:j+w,:j].copy_(y[:j,j:j+w].T)
    return y

def evaluate(x,prog,mask,path):
    # native: FP32 block boundaries and linear combinations, operand
    # precision dictated by the stored square matrix. Grams use FP32.
    # replay: FP64 arithmetic plus specified stores. ref: all FP64.
    dt=S if path=='native' else D
    native=path=='native'
    t=0
    def store(y):
        nonlocal t
        target=dt if path=='ref' else (H if mask[t]=='0' else S)
        t+=1
        return symmetric(y).to(dtype=target)
    a=x.to(dt)
    for residual,ops in prog:
        assert not residual
        buf={0:store(torch.mm(a,a.T))}
        for k,i,j,p,q,r in ops:
            low=native and buf[i].dtype==H
            b=buf[i] if low else buf[i].to(dt)
            y=mm(b,b,low);del b
            y.mul_(p)
            lin=buf[j].to(dt)
            y.add_(lin,alpha=q)
            if r:y.diagonal().add_(r)
            del lin
            buf[k]=store(y); del y
        last=buf[k];del buf
        low=native and last.dtype==H
        b=last if low else last.to(dt)
        del last
        a=mm(b,a,low);del b
    assert t==12
    return a

