"""Spectral-pair calculations in binary64 for proposing dual weights. The verifier uses outward bounds."""
import numpy as np
from scipy.optimize import minimize


def transfers(lam, steps):
    """Return source-to-output gains on orthonormal symmetric coordinates.

    Sources 0..k: Gram store then k inner stores. Exact X has singular values
    sqrt(lam). Steps (w,i,r,a,b,c) overwrite buffer w with a B_i^2+b B_r+c I.
    """
    lam = np.asarray(lam, dtype=float)
    if np.any(lam < 0):
        raise ValueError('Ideal Gram eigenvalues must be nonnegative')
    n, ns = len(lam), len(steps) + 1
    qi, qj = np.triu_indices(n)
    nq = len(qi)
    beta = {0: lam.copy()}
    sens = {0: np.zeros((ns, nq))}
    sens[0][0] = 1
    trajectory = []
    for s, (w, i, r, a, b, c) in enumerate(steps, 1):
        bi, br = beta[i], beta[r]
        new = a*bi**2 + b*br + c
        hs = a*(bi[qi]+bi[qj])*sens[i] + b*sens[r]
        hs[s] += 1
        trajectory.append(dict(M=float(np.max(np.abs(bi))),
                               norm=float(np.linalg.norm(new)), beta=new.copy()))
        beta[w], sens[w] = new, hs
    weight = np.sqrt((lam[qi]+lam[qj])/2)
    return sens[steps[-1][0]]*weight, trajectory, (qi,qj), beta[steps[-1][0]]


def robust_gain(K, eps, tol=1e-11):
    """Exact-in-the-model formula, evaluated numerically, with dual gap.

    max_{p in simplex} sum_s eps_s sqrt(sum_q K_sq^2 p_q).
    Returns feasible lower value and analytical supporting-plane upper value.
    Floating-point rounding of these returned values is not certified.
    """
    K, eps = np.asarray(K), np.asarray(eps)
    active = (eps > 0) & (np.max(np.abs(K), axis=1) > 0)
    A = (eps[active,None]*K[active])**2
    if not A.size:
        return dict(lower=0., upper=0., p=np.full(K.shape[1],1/K.shape[1]), gap=0.)
    # Positive scaling prevents loss of optimizer accuracy for tiny budgets.
    scale = np.sqrt(A.max()); A /= scale**2
    def fg(p):
        v = np.sqrt(np.maximum(A@p, 1e-300))
        return v.sum(), .5*(A/v[:,None]).sum(axis=0)
    q = K.shape[1]
    res = minimize(lambda p: -fg(p)[0], np.full(q,1/q),
                   jac=lambda p: -fg(p)[1], method='SLSQP',
                   bounds=[(0,1)]*q,
                   constraints={'type':'eq','fun':lambda p:p.sum()-1,
                                'jac':lambda p:np.ones(q)},
                   options={'ftol':tol,'maxiter':2000})
    p = np.maximum(res.x,0); p /= p.sum()
    # Mix a small strictly positive point so all nonzero rows have derivatives.
    p = (1-1e-12)*p+1e-12/q
    f,g = fg(p)
    lower = scale*f
    upper = scale*(.5*f+g.max())
    simple = np.sum(eps*np.max(np.abs(K),axis=1))
    upper = min(upper,simple)
    return dict(lower=float(lower),upper=float(upper),p=p,
                gap=float(max(0,upper-lower)), optimizer_success=bool(res.success))


def finite_bound(lam, steps, unit_roundoffs, floors=None):
    """A priori storage-only finite-error bound, including quadratic sources.

    Each entry store satisfies |fl(z)-z| <= u |z| + floor. For FP16 with
    gradual underflow floor=2^-25 is sufficient (can use 0 when normal).
    Does not cover overflow, coefficients, arithmetic, or input-X rounding.
    """
    lam = np.asarray(lam); n = len(lam)
    u = np.asarray(unit_roundoffs)
    floors = np.zeros_like(u) if floors is None else np.asarray(floors)
    K, traj, pairs, beta = transfers(lam,steps)
    eps = [float(u[0]*np.linalg.norm(lam)+n*floors[0])]
    quad = [0.]
    d = {0:eps[0]}
    for s,(w,i,r,a,b,c) in enumerate(steps,1):
        di,dr = d[i],d[r]
        pre = abs(a)*(2*traj[s-1]['M']*di+di*di)+abs(b)*dr
        es = u[s]*(traj[s-1]['norm']+pre)+n*floors[s]
        eps.append(es); quad.append(abs(a)*di*di); d[w] = pre+es
    sharp = robust_gain(K,np.array(eps)+quad)
    linear = robust_gain(K,eps)
    return dict(bound=sharp['upper'],linear=linear['upper'],
                norm_recurrence=d[steps[-1][0]]*np.sqrt(lam.max()),
                eps=np.array(eps),quadratic=np.array(quad),K=K,
                gap=sharp['gap'])


def evaluate(X,steps,errors=None):
    B={0:X@X.T}
    if errors is not None: B[0]=B[0]+errors[0]
    for s,(w,i,r,a,b,c) in enumerate(steps,1):
        new=a*(B[i]@B[i])+b*B[r]+c*np.eye(len(X))
        if errors is not None: new=new+errors[s]
        B[w]=new
    return B[steps[-1][0]]@X


def symmetric_vector(E,pairs):
    i,j=pairs
    return E[i,j]*np.where(i==j,1,np.sqrt(2))


def symmetric_matrix(e,pairs,n):
    i,j=pairs
    E=np.zeros((n,n)); E[i,j]=e/np.where(i==j,1,np.sqrt(2)); E[j,i]=E[i,j]
    return E
