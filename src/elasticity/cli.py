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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="elasticity", description=__doc__)
    parser.add_argument("--products", type=int, default=20)
    parser.add_argument("--stores", type=int, default=30)
    parser.add_argument("--weeks", type=int, default=104)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--table", action="store_true", help="also print every product")
    args = parser.parse_args(argv)
    try:
        sales = generate(
            products=args.products, stores=args.stores, weeks=args.weeks, seed=args.seed
        )
        fits = fit_all(sales)
        print(summary(sales, fits))
    except ValueError as error:
        print(f"elasticity: {error}")
        return 2
    if args.table:
        print()
        print(table(fits))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
