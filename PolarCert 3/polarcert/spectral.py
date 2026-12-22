"""Section 3 and fixed-spectrum certificates for one polynomial block."""
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
import numpy as np

from . import coefficients
from ._rational import rational_model, sqrt_bounds, exact
from .interval import SCHEMES

# (destination, squared operand, linear operand, a, b, c) for a*B_i^2+b*B_j+cI.
QUINTIC = ((1, 0, 0, F(3, 8), F(-10, 8), F(15, 8)),)


def block(scheme, index=0):
    """Return the scalar instructions for a single zero-based block."""
    if scheme not in SCHEMES or index not in (0, 1):
        raise ValueError("Expected a supported scheme and block 0 or 1")
    residual, instructions = getattr(coefficients, scheme.replace('-', '_'))[index]
    if residual:
        raise ValueError("This interface requires a nonresidual block")
    return instructions


def propagation(gram_eigenvalues, steps=QUINTIC):
    """Exact signed transfers. Supply the spectrum of XX^T including repetitions.

    Returns compressed eigenvalues, multiplicities, zero-based pairs, signed
    coefficients before the final multiplication, and squared gains K2.
    Decimal strings and Fraction objects avoid binary rounding of rational inputs.
    """
    counts = Counter(exact(x) for x in gram_eigenvalues)
    steps = tuple((w,i,j,exact(a),exact(b),exact(c)) for w,i,j,a,b,c in steps)
    known = {0}
    for w, i, j, a, b, c in steps:
        if i not in known or j not in known:
            raise ValueError("Operand used before its first write")
        known.add(w)
    model = rational_model(counts, steps)
    model['multiplicities'] = tuple(counts.values())
    model['norms'] = tuple(sqrt_bounds(sum(k*x*x for k, x in
                            zip(counts.values(), values)))[1]
                           for values in model['spectra'])
    del model['traj']
    return model


@dataclass(frozen=True)
class JointBounds:
    lower: F
    upper: F
    weights: tuple[F, ...]
    iterations: int
    converged: bool

    @property
    def relative_gap(self):
        return float((self.upper-self.lower)/self.upper) if self.upper else 0.


def _exchange(H, tol, limit):
    # Pairwise exchange from the five-solver benchmark. A floating-point
    # iterate is only a candidate. Bounds are recomputed with rationals.
    w = np.zeros(H.shape[1])
    w[np.sqrt(H).sum(axis=0).argmax()] = 1.
    for it in range(limit):
        v = H @ w
        b = np.sqrt(np.maximum(v, 1e-200))
        g = (1/b) @ H
        i = int(g.argmax())
        active = np.flatnonzero(w)
        j = active[g[active].argmin()]
        if i == j or g[i] <= (1 + tol)*sum(b):
            return w, it
        d = H[:, i] - H[:, j]
        lo, hi = 0., w[j]
        def slope(s):
            return d @ (1 / np.sqrt(np.maximum(v+s*d, 1e-200)))
        if slope(hi) < 0:
            for _ in range(52):
                mid = (lo+hi)/2
                if slope(mid) > 0:
                    lo = mid
                else:
                    hi = mid
        w[j] -= hi
        w[i] += hi
    return w, limit


def joint_error(squared_gains, budgets, *, rtol=1e-7, max_iter=5000):
    """Enclose the first-order maximum for independent Frobenius balls.

    Rows of squared_gains correspond to sources, columns to spectral pairs.
    The gap is relative to the upper endpoint. Bounds remain valid when
    the numerical exchange loop stops before meeting the requested gap.
    """
    e = tuple(map(exact, budgets))
    k = [tuple(map(exact, row)) for row in squared_gains]
    if not k or not k[0] or len(e) != len(k) or any(len(v) != len(k[0]) for v in k):
        raise ValueError("Expected a nonempty rectangular array and one budget per row")
    if min(e) < 0 or any(min(row) < 0 for row in k):
        raise ValueError("Squared gains and budgets must be nonnegative")
    if not 0 < rtol < 1 or type(max_iter) != int or max_iter < 1:
        raise ValueError("Invalid relative tolerance or iteration limit")
    n = len(k[0])
    A = [[b*b*x for x in row] for b,row in zip(e,k) if b and any(row)]
    if not A:
        return JointBounds(F(0), F(0), (F(1),)+(F(0),)*(n-1), 0, True)
    scale = max(map(max,A))
    H = np.array([[float(a/scale) for a in row] for row in A])
    point, it = _exchange(H, rtol, max_iter)
    p = tuple(F(float(x)) for x in point)
    mass = sum(p)
    w = tuple(x/mass for x in p)
    # Normalize the square roots for small as well as large budgets.
    def roots(x):
        if not x:
            return F(0), F(0)
        exp = (x.numerator.bit_length()-x.denominator.bit_length())//2
        factor = F(2)**exp
        l, u = sqrt_bounds(x/(factor*factor))
        return l*factor, u*factor
    ell = [sum(a*x for a,x in zip(row,w) if x) for row in A]
    lower = sum(roots(x)[0] for x in ell)
    b = [roots(x)[1] if x else roots(max(row))[1]/10**24 for row,x in zip(A,ell)]
    upper_sq = sum(b)*max(sum(x/t for x,t in zip(col,b)) for col in zip(*A))
    upper = min(roots(upper_sq)[1],sum(roots(max(row))[1] for row in A))
    return JointBounds(lower, upper, w, it, upper-lower <= F(str(rtol))*upper)


@dataclass(frozen=True)
class SpectrumCertificate:
    certified: bool
    absolute_upper: F | None
    normalized_upper: F | None
    overflow_unresolved_at: int | None


def certify_spectrum(gram_eigenvalues, mask, *, steps=QUINTIC, tolerance=0.01,
                     method="joint"):
    """Proposition 4.2 for one block. tolerance is normalized by sqrt(m)."""
    model = propagation(gram_eigenvalues, steps)
    if not isinstance(mask, str) or set(mask)-set('01') or len(mask)!=len(model['norms']):
        raise ValueError("One bit per store, including the initial Gram store")
    if method not in ('joint','separate') or F(str(tolerance))<=0:
        raise ValueError("Expected joint or separate and a positive tolerance")
    m = sum(model['multiplicities'])
    v, radii = [], {}
    def gain(rows):
        if method=='joint':
            return joint_error(rows,v).upper
        return sum(e*sqrt_bounds(max(row))[1] for row,e in zip(rows,v))
    for t,(bit,norm) in enumerate(zip(mask,model['norms'])):
        q,pre,w = F(0),F(0),0
        if t:
            w,i,_,a,_,_ = model['steps'][t-1]
            q = abs(F(a))*radii[i]**2
            pre = gain(model['prefixes'][t-1][:-1])+q
        single = bit=='1'
        if norm+pre > ((2**24-1)*2**104 if single else 65504):
            return SpectrumCertificate(False,None,None,t+1)
        eps = (norm+pre)/2**(24 if single else 11) + F(m,2**(150 if single else 25))
        v.append(q+eps)
        radii[w] = pre+eps
    bound = gain(model['K2'])
    normalized = bound/sqrt_bounds(m)[0]
    return SpectrumCertificate(normalized<=F(str(tolerance)), bound, normalized, None)
