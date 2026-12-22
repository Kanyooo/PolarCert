"""Bounds and search for twelve chronological writes in two-block schemes."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from importlib.resources import files
import json
import math

import numpy as np

from ._rational import exact
from . import _diagonal, _grid, _screen, _wide

SCHEMES = tuple(_grid.NAMES)


@dataclass(frozen=True)
class Certificate:
    mask: str
    upper: float
    certified: bool
    by_scheme: dict[str, float]
    grid: tuple[int, int, int]


@dataclass(frozen=True)
class Selection:
    status: str
    mask: str | None
    k_lower: int
    k_upper: int | None
    upper: float | None
    excluded: int
    checked: tuple[Certificate, ...]


def _parameters(schemes, interval, m, tolerance):
    if not __debug__:
        raise RuntimeError("Use an interpreter with assertions enabled.")
    names = (schemes,) if isinstance(schemes, str) else tuple(schemes)
    if not names or not set(names) <= set(SCHEMES) or len(set(names)) != len(names):
        raise ValueError(f"Choose distinct schemes from {SCHEMES}")
    if type(m) is not int or not 16 <= m <= 2**53:
        raise ValueError("max_rows must be an integer in [16, 2**53]")
    a, b = map(exact, interval)
    tau = Fraction(str(tolerance))
    if not (0 <= a < b <= 1 and tau > 0):
        raise ValueError("Require 0 <= a < b <= 1 and a positive normalized tolerance")
    if float(a) == float(b) or float(b) < 1e-12:
        raise ValueError("The requested interval is too small for this grid implementation")
    return names, (a, b), tau


def _grid_for(band, m):
    if band == (0.375, 0.75) and m <= 3584:
        return (1024 if m == 3072 else 512, 32768, 1)
    return (512, 16384, 4)


def certify_interval(mask, *, singular_interval=(0.375, 0.75), max_rows=3072,
                     schemes=SCHEMES, tolerance=0.01, method="joint", grid=None):
    """Enclose normalized finite storage error for all 16 <= m <= max_rows.

    grid = (J, K, pool). Input endpoints specify singular values, not Gram
    eigenvalues. The tolerance uses decimal semantics. Arithmetic between
    stores is exact. Infinite bounds indicate inconclusive range checks.
    """
    names, band, tau = _parameters(schemes, singular_interval, max_rows, tolerance)
    if not isinstance(mask, str) or len(mask) != 12 or set(mask) - set('01'):
        raise ValueError("Expected 12 chronological binary digits, 1 for FP32")
    if method not in ('joint', 'separate'):
        raise ValueError("method must be joint or separate")
    J, K, pool = _grid_for(band, max_rows) if grid is None else grid
    if any(type(n) is not int or n < 1 for n in (J, K, pool)) or any(
            n & (n - 1) or n < 256 for n in (J, K)):
        raise ValueError("J and K must be powers of two >= 256, pool a positive integer")
    h = _grid.up(np.sqrt(float(max_rows)))
    bounds = {}
    with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
        for name in names:
            try:
                upper = float(_grid.complete(name, band, h, mask, J, K,
                                             2 if method == 'joint' else 0, pool)[-1])
            except (FloatingPointError, OverflowError):
                upper = math.inf
            bounds[name] = upper if math.isfinite(upper) and upper >= 0 else math.inf
    worst = max(bounds.values())
    ok = math.isfinite(worst) and Fraction(worst) <= tau
    return Certificate(mask, worst, ok, bounds, (J, K, pool))


@lru_cache(maxsize=1)
def witnesses():
    """Recheck Appendix D. Each row forces an FP32 hit on its support.

    Fields are scheme, row count, min/max input singular values, one-based
    support, and a downward-rounded bound for the normalized error.
    """
    if not __debug__:
        raise RuntimeError("Witness checks require Python assertions")
    rows = []
    for w in _diagonal.COMMON + [_diagonal.JOINT, _diagonal.SINGLE]:
        name, m, x, z, errs = w
        val = _diagonal.check(*w)
        rows.append((name.replace('_', '-'), m, min(x, z), max(x, z),
                     tuple(i+1 for i in errs), Fraction(val, 10**12)))
    for w in json.loads(files('polarcert').joinpath('original.json').read_text()):
        val = _wide.verify(w)
        assert val == w['floor_e12'] and not w['subnormal']
        x = [float.fromhex(t) for t in w['input']]
        rows.append((w['scheme'].replace('_', '-'), w['m'], min(x), max(x),
                     tuple(int(i)+1 for i in w['errors']), Fraction(val, 10**12)))
    return tuple(rows)


def select_precision(*, schemes=SCHEMES, singular_interval=(0.375, 0.75),
                     max_rows=3072, tolerance=0.01, formats=('fp16','fp32'),
                     max_refinements=4, grid=None):
    """Screen every layout, refine promising candidates, and bound k*.

    OPTIMAL requires matching witness and upper counts. For BOUNDED only
    an interval is known. UNRESOLVED means no tested upper bound sufficed.
    No failed upper bound is used to exclude a layout.
    """
    if tuple(str(f).lower() for f in formats) != ('fp16', 'fp32'):
        raise ValueError("Supported formats are ('fp16','fp32')")
    if type(max_refinements) is not int or max_refinements < 1:
        raise ValueError("max_refinements must be a positive integer")
    names, band, tau = _parameters(schemes, singular_interval, max_rows, tolerance)
    supports = [s for name, m, a, b, s, err in witnesses()
                if name in names and m <= max_rows and band[0] <= a and b <= band[1]
                and (tau <= Fraction(1,100) or err > tau)]
    masks = _screen.pat(12)
    live = [i for i,k in enumerate(masks) if all(any(k[t-1]=='1' for t in s) for s in supports)]
    lower = min(masks[i].count('1') for i in live)
    h = _grid.up(np.sqrt(float(max_rows)))
    # These scores determine the search order only.
    with np.errstate(all='ignore'):
        scores = np.maximum.reduce([_screen.quick(band, name, h) for name in names])
    scores[~np.isfinite(scores)] = np.inf
    groups = {}
    for i in sorted(live, key=lambda i: (scores[i],i)):
        groups.setdefault(masks[i].count('1'), []).append(i)
    order = [groups[lower][0]]
    viable = [k for k in sorted(groups) if scores[groups[k][0]] <= float(tau)]
    if viable:
        order.append(groups[viable[0]][0])
    order.extend([groups.get(lower+1,[4095])[0], 4095])
    order.extend(i for k in sorted(groups) for i in groups[k])
    tested = []
    best = None
    for i in dict.fromkeys(order):
        mask = masks[i]
        if best and mask.count('1') >= best.mask.count('1'):
            continue
        cert = certify_interval(mask, schemes=names, singular_interval=band,
                                max_rows=max_rows, tolerance=tau, grid=grid)
        tested.append(cert)
        if cert.certified:
            best = cert
        if len(tested) >= max_refinements or (best and best.mask.count('1') == lower):
            break
    high = best.mask.count('1') if best else None
    status = 'OPTIMAL' if high == lower else ('BOUNDED' if best else 'UNRESOLVED')
    return Selection(status, best.mask if best else None, lower, high,
                     best.upper if best else None, 4096-len(live), tuple(tested))
