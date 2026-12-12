"""Log-log demand models fitted by least squares, with robust standard errors.

In a log-log model the coefficient on log(price) is the elasticity: the percentage
change in units for a one percent change in price. Two fits per product are compared:

- ``naive``: log(units) on log(price) alone, the first model most analyses run.
- ``controlled``: adds a promotion flag and store and week fixed effects, so the price
  coefficient is identified from price differences within the same store and week
  pattern, not from promotions that also had a display or fell in a busy week.

Standard errors are heteroskedasticity-robust (HC1), and intervals are 95% normal
intervals. They assume rows are independent given the controls; weekly sales of one
product in one store are not, which is a known limit stated in the README.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from elasticity.simulate import Sales

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    def covers(self, truth: float) -> bool:
        return self.low <= truth <= self.high


@dataclass(frozen=True)
class ProductFit:
    product: int
    true_elasticity: float
    naive: Estimate
    controlled: Estimate
    promo_lift: Estimate  # multiplicative, from the controlled model


def ols(
    x: np.ndarray, y: np.ndarray, clusters: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and robust standard errors: HC1, or cluster-robust (CR1) when
    ``clusters`` gives each row's group, so rows in one group may be correlated."""
    n, k = x.shape
    if n <= k:
        raise ValueError(f"{n} rows cannot fit {k} coefficients")
    coef, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ coef
    bread = np.linalg.pinv(x.T @ x)
    if clusters is None:
        meat = (x * resid[:, None] ** 2).T @ x
        cov = bread @ meat @ bread * n / (n - k)
    else:
        groups, index = np.unique(clusters, return_inverse=True)
        g = groups.size
        if g < 2:
            raise ValueError("cluster-robust errors need at least two clusters")
        scores = np.zeros((g, k))
        np.add.at(scores, index, x * resid[:, None])
        cov = bread @ (scores.T @ scores) @ bread * (g / (g - 1)) * ((n - 1) / (n - k))
    return coef, np.sqrt(np.diag(cov))


def _dummies(codes: np.ndarray) -> np.ndarray:
    """One column per level after the first."""
    levels = np.unique(codes)
    out: np.ndarray = (codes[:, None] == levels[None, 1:]).astype(float)
    return out


def fit_product(sales: Sales, product: int, cluster: bool = False) -> ProductFit:
    """Both fits for one product. With ``cluster``, standard errors are clustered by
    store, which allows any correlation between one store's weeks."""
    rows = sales.product == product
    groups = sales.store[rows] if cluster else None
    y = np.log(sales.units[rows])
    log_price = np.log(sales.price[rows])
    ones = np.ones(rows.sum())

    coef, se = ols(np.column_stack([ones, log_price]), y, groups)
    naive = Estimate(coef[1], coef[1] - Z95 * se[1], coef[1] + Z95 * se[1])

    promo = sales.promotion[rows].astype(float)
    x = np.column_stack(
        [ones, log_price, promo, _dummies(sales.store[rows]), _dummies(sales.week[rows])]
    )
    coef, se = ols(x, y, groups)
    controlled = Estimate(coef[1], coef[1] - Z95 * se[1], coef[1] + Z95 * se[1])
    lift = Estimate(
        float(np.exp(coef[2])),
        float(np.exp(coef[2] - Z95 * se[2])),
        float(np.exp(coef[2] + Z95 * se[2])),
    )
    return ProductFit(product, float(sales.true_elasticity[product]), naive, controlled, lift)


def fit_all(sales: Sales, cluster: bool = False) -> list[ProductFit]:
    return [fit_product(sales, p, cluster) for p in range(sales.true_elasticity.size)]


def naive_promo_lift(sales: Sales, product: int) -> float:
    """Mean units in promotion weeks over mean units in other weeks: what a report
    comparing the two would call the promotion's lift. It mixes the display effect with
    the price cut and the busy weeks promotions fall in."""
    rows = sales.product == product
    units, promo = sales.units[rows], sales.promotion[rows]
    if promo.all() or not promo.any():
        raise ValueError("need both promotion and regular weeks")
    return float(units[promo].mean() / units[~promo].mean())


@dataclass(frozen=True)
class PartnerFit:
    own: Estimate
    cross: Estimate
    promo_lift: Estimate


def fit_with_partner(sales: Sales, product: int) -> PartnerFit:
    """The controlled model with the substitute partner's log price added.

    Returns the own-price elasticity, the cross-price elasticity and the promotion lift.
    When the partner tends to be on promotion in the same weeks, leaving its price out
    mostly hurts the promotion lift: the sales a shared promotion loses to the partner
    are credited to the promotion flag, so the display looks weaker than it is.
    """
    if sales.true_cross_elasticity <= 0:
        raise ValueError("these sales have no substitute pairs")
    rows = sales.product == product
    partner = sales.product == (product ^ 1)
    y = np.log(sales.units[rows])
    own = np.log(sales.price[rows])
    other = np.log(sales.price[partner])  # same store and week order as the own rows
    x = np.column_stack(
        [
            np.ones(rows.sum()),
            own,
            other,
            sales.promotion[rows].astype(float),
            _dummies(sales.store[rows]),
            _dummies(sales.week[rows]),
        ]
    )
    coef, se = ols(x, y)
    return PartnerFit(
        Estimate(coef[1], coef[1] - Z95 * se[1], coef[1] + Z95 * se[1]),
        Estimate(coef[2], coef[2] - Z95 * se[2], coef[2] + Z95 * se[2]),
        Estimate(
            float(np.exp(coef[3])),
            float(np.exp(coef[3] - Z95 * se[3])),
            float(np.exp(coef[3] + Z95 * se[3])),
        ),
    )
