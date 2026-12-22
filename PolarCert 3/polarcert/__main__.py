"""Command-line access to the two-block certificate."""
from argparse import ArgumentParser
from . import SCHEMES, certify_interval, select_precision


def main():
    p = ArgumentParser(description="PolarCert | normalized storage error on a singular-value interval")
    p.add_argument("--interval", nargs=2, default=("3/8", "3/4"), metavar=("LOW", "HIGH"))
    p.add_argument("--max-rows", type=int, default=3072)
    p.add_argument("--tolerance", default="0.01")
    p.add_argument("--schemes", nargs="+", choices=SCHEMES, default=SCHEMES)
    p.add_argument("--mask", help="check a single chronological 12-bit mask")
    p.add_argument("--separate", action="store_true", help="use separate bounds with --mask")
    args = p.parse_args()
    params = dict(singular_interval=args.interval, max_rows=args.max_rows,
                  tolerance=args.tolerance, schemes=args.schemes)
    if args.separate and args.mask is None:
        p.error("--separate requires --mask")
    try:
        if args.mask is not None:
            c = certify_interval(args.mask, method="separate" if args.separate else "joint", **params)
            print("CERTIFIED" if c.certified else "UNRESOLVED", c.mask)
            print("Per scheme:", c.by_scheme)
            print("Normalized upper bound:", c.upper)
        else:
            s = select_precision(**params)
            print(s.status, s.mask or "")
            print("FP32 writes:", s.k_lower, "to", s.k_upper if s.k_upper is not None else "unknown")
            print("Excluded by verified witnesses:", s.excluded, "of 4096")
            print("Normalized upper bound:", s.upper)
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
