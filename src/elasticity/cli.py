"""elasticity: fit naive and controlled demand models on synthetic sales with a known truth."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Sequence

from elasticity.models import ProductFit, fit_all, naive_promo_lift
from elasticity.simulate import Sales, generate


def summary(sales: Sales, fits: Sequence[ProductFit]) -> str:
    n = len(fits)
    naive_err = [f.naive.value - f.true_elasticity for f in fits]
    ctrl_err = [f.controlled.value - f.true_elasticity for f in fits]
    lifts = [f.promo_lift.value for f in fits]
    naive_lifts = [naive_promo_lift(sales, f.product) for f in fits]
    truth = sales.true_promo_lift
    lines = [
        f"{n} products. Elasticity error is estimate minus truth (negative: overstated).",
        f"{'model':<12}{'mean error':>12}{'mean |error|':>14}{'95% CI covers truth':>22}",
        f"{'naive':<12}{statistics.mean(naive_err):>12.2f}"
        f"{statistics.mean(abs(e) for e in naive_err):>14.2f}"
        f"{sum(f.naive.covers(f.true_elasticity) for f in fits):>16} of {n}",
        f"{'controlled':<12}{statistics.mean(ctrl_err):>12.2f}"
        f"{statistics.mean(abs(e) for e in ctrl_err):>14.2f}"
        f"{sum(f.controlled.covers(f.true_elasticity) for f in fits):>16} of {n}",
        "",
        f"Promotion lift (true {truth:.2f}x): controlled model {statistics.mean(lifts):.2f}x, "
        f"its 95% CI covers the truth for {sum(f.promo_lift.covers(truth) for f in fits)} of {n}; "
        f"promotion weeks over other weeks {statistics.mean(naive_lifts):.2f}x",
    ]
    return "\n".join(lines)


def table(fits: Sequence[ProductFit]) -> str:
    lines = [f"{'product':>7}{'true':>8}{'naive':>8}{'controlled':>12}{'95% CI':>18}"]
    for f in fits:
        ci = f"[{f.controlled.low:.2f}, {f.controlled.high:.2f}]"
        lines.append(
            f"{f.product:>7}{f.true_elasticity:>8.2f}{f.naive.value:>8.2f}"
            f"{f.controlled.value:>12.2f}{ci:>18}"
        )
    return "\n".join(lines)


def coverage(
    seeds: int, noise_ar: float, products: int, stores: int, weeks: int
) -> list[tuple[str, int, int]]:
    """How often the controlled model's 95% interval covers the true elasticity, over
    ``seeds`` generated datasets, with HC1 and with store-clustered errors."""
    rows = []
    for name, cluster in (("HC1", False), ("clustered by store", True)):
        hits = total = 0
        for seed in range(seeds):
            sales = generate(
                products=products, stores=stores, weeks=weeks, noise_ar=noise_ar, seed=seed
            )
            fits = fit_all(sales, cluster=cluster)
            hits += sum(f.controlled.covers(f.true_elasticity) for f in fits)
            total += len(fits)
        rows.append((name, hits, total))
    return rows


def _too_small(stores: int, weeks: int) -> str | None:
    """Why a panel this size cannot be fitted, in terms of the options, or None.

    The controlled model has an intercept, price, promotion and one effect for every
    store and every week but the first, so it needs more store-weeks per product than
    stores + weeks + 1 coefficients.
    """
    if stores < 1 or weeks < 1:
        return None  # generate() reports this case itself
    coefficients = stores + weeks + 1
    if stores * weeks > coefficients:
        return None
    return (
        f"{stores} stores x {weeks} weeks give {stores * weeks} rows per product, but the "
        f"controlled model has {coefficients} coefficients; use at least 2 stores and enough "
        "weeks that stores x weeks is larger (2 stores need 4 weeks)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="elasticity", description=__doc__)
    parser.add_argument("--products", type=int, default=20)
    parser.add_argument("--stores", type=int, default=30)
    parser.add_argument("--weeks", type=int, default=104)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--table", action="store_true", help="also print every product")
    parser.add_argument(
        "--noise-ar", type=float, default=0.0, help="AR(1) coefficient of the weekly noise"
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="give the controlled model's intervals with errors clustered by store",
    )
    parser.add_argument(
        "--coverage",
        type=int,
        metavar="SEEDS",
        help="instead, report interval coverage over this many generated datasets",
    )
    args = parser.parse_args(argv)
    too_small = _too_small(args.stores, args.weeks)
    if too_small:
        print(f"elasticity: {too_small}")
        return 2
    if args.coverage is not None:
        if args.cluster:
            print("elasticity: --coverage already reports both HC1 and clustered errors")
            return 2
        try:
            rows = coverage(args.coverage, args.noise_ar, args.products, args.stores, args.weeks)
        except ValueError as error:
            print(f"elasticity: {error}")
            return 2
        print(f"95% interval coverage of the controlled model, noise AR {args.noise_ar:g}:")
        for name, hits, total in rows:
            print(f"  {name:<20}{hits:>5} of {total} ({hits / total:.1%})")
        return 0
    try:
        sales = generate(
            products=args.products,
            stores=args.stores,
            weeks=args.weeks,
            noise_ar=args.noise_ar,
            seed=args.seed,
        )
        fits = fit_all(sales, cluster=args.cluster)
        print(summary(sales, fits))
        if args.cluster:
            print(f"Intervals use errors clustered by store ({args.stores} clusters).")
    except ValueError as error:
        print(f"elasticity: {error}")
        return 2
    if args.table:
        print()
        print(table(fits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
